# Intervention-Identified Skill Utility for Agent-Oriented Skill Retrieval

## Motivation

Across the tool-retrieval literature, the signal used to rank retrieved skills is trajectory-level task success, which conflates a skill's intrinsic capability match with the executing agent's competence; Skill-Venus trains its searcher with masked contrastive supervision derived from skill relevance, adoption, and utility extracted from agent trajectories, and ToolGen folds retrieval into generation while still evaluating against aggregate task completion. The structural failure is one of identifiability: because each trajectory observes only the skill-agent pairing that happened, the utility attributed to a skill cannot be separated from the competence of the agent that executed it, so a skill that succeeds only with strong agents is indistinguishable from a genuinely better skill. This confound recurs across both the generation-based (ToolGen) and search-based (Skill-Venus) branches, making utility estimates non-transferable when the downstream agent's competence differs from the training agents'.

## Key Insight

Replaying the same skill across agents of varying competence and the same agent across skills yields a crossed skill-by-agent design in which skill intrinsic capability match and agent execution competence are separately identifiable up to a monotone link, so the confounded trajectory-level utility that Skill-Venus optimizes can be replaced by a competence-adjusted skill effect that transfers across agents.

## Method

**What it is.** We introduce CIRUS (Competence-Identified Retrieval Utility from Skill interventions), a two-factor latent-variable estimator that takes as input a crossed intervention log of (skill, agent, task, outcome) tuples and produces a per-skill competence-adjusted utility score, which is then used to re-rank the candidate list returned by a Skill-Venus-style searcher before the agent loads a skill.

**How it works.**

```pseudocode
INPUT: searcher S (Skill-Venus masked-contrastive), skill library K (|K|=47,000 as in ToolGen),
       probe agent pool A = {a_1..a_m} with m=5 competence tiers (GPT-4o, Claude 3.5 Sonnet,
       Llama-3.1-70B, Llama-3.1-8B, Mistral-7B), probe task suite T_probe (|T_probe|=2,000 tasks,
       each matched to 3 skills), intervention budget B=15,000 (skill,agent,task) runs,
       ridge penalty lambda=1.0

PHASE 1 - Crossed intervention probing:
  sample B=15,000 (skill, agent, task) triples via stratified sampling:
    - 500 skills sampled uniformly from K (stratified by Skill-Venus retrieval frequency quartile)
    - for each sampled skill, all m=5 agents run on 6 tasks matched to that skill (500*5*6=15,000)
  for each triple:
    run agent a on task t with skill k loaded -> outcome y[k,a,t] in {0,1}
  build crossed design matrix D with one row per (k,a,t):
    D = [ onehot(k) | onehot(a) | task_features(t) ]
    task_features(t): 768-d mean-pooled sentence embedding from all-MiniLM-L6-v2

PHASE 2 - Two-factor decomposition:
  fit logistic model  P(y=1) = sigma( u_k + c_a + w^T f(t) )
    u_k : intrinsic skill capability-match effect (the target)
    c_a : agent execution-competence effect (the confound)
    w^T f(t) : task difficulty term
  solve by penalized IRLS with lambda=1.0 on ||u||_2 and ||c||_2 (w unpenalized);
  fix gauge by centering sum_a c_a = 0 (identifiability anchor)
  [Explicit assumption A: skill and agent effects are additive in log-odds (no skill-by-agent
   interaction), and probe tasks are exchangeable across agents. This assumption is stated
   plainly and tested in Phase 2b.]

PHASE 2b - Interaction specification test (verification of assumption A):
  fit saturated model with skill-by-agent interaction:
    P(y=1) = sigma( u_k + c_a + i_{k,a} + w^T f(t) )
    where i_{k,a} is a free parameter for each observed (k,a) cell (500*5=2,500 parameters)
  compute likelihood-ratio test statistic LR = 2*(logL_saturated - logL_additive)
  under null of no interaction, LR ~ chi-squared with df = 2,500 - (500+5-1) = 1,996
  report p-value and fraction of variance explained by interaction:
    R2_interaction = 1 - (deviance_additive / deviance_saturated)
  if R2_interaction > 0.05 (pre-registered threshold), the additive model is rejected;
  in that case, define the target as the conditional effect u_k + i_{k,a_target} for the
  target agent, estimated by fitting the saturated model on the probe cells and using
  empirical Bayes shrinkage (prior variance = 0.1) for unprobed (k,a) cells.

PHASE 3 - Competence-adjusted re-ranking:
  for a query q at retrieval time from agent a_target:
    candidates = S(q, K)                     # top-N=20 from Skill-Venus
    for k in candidates:
      if additive model accepted (R2_interaction <= 0.05):
        score(k) = u_k + c_{a_target} + w^T f(t_current)
      else:
        score(k) = u_k + c_{a_target} + i_{k,a_target} + w^T f(t_current)
    return candidates sorted by score(k) descending
```

**Why this design.** We chose a *crossed intervention design* (every skill replayed under multiple agents) over passive trajectory mining because passive logs contain each skill under essentially one agent, leaving u_k and c_a non-separable; the cost is an active probing budget proportional to |K| x |A|, which we amortize by probing only a stratified subset (500 skills x 5 agents x 6 tasks = 15,000 runs) and fitting a low-rank extension to unprobed skills. We chose a *linear-logistic additive decomposition with a centering gauge* over a learned disentanglement head because the additive structure plus the sum-to-zero anchor gives a concrete identifiability condition rather than an asserted independence; the cost is that residual skill-agent interaction effects are absorbed into noise, so strongly synergistic skill-agent pairs are under-credited. We chose to *re-rank only the top-N Skill-Venus candidates* rather than replace the searcher, because the searcher already supplies high-recall candidate generation and our estimator only needs to fix ordering within a small set; the cost is that a skill the searcher never retrieves cannot be rescued. A domain expert would not describe this as a variant of Skill-Venus: Skill-Venus trains a contrastive retriever directly on trajectory-derived utility, whereas CIRUS leaves the retriever untouched and post-hoc corrects its ranking with an identified skill effect estimated from a design the retriever never sees.

**Why this measures what we claim.** The fitted coefficient u_k measures *intrinsic skill capability match* because the crossed design holds agent identity exchangeable across skills, so under the additive-logistic assumption u_k equals the skill's average log-odds contribution net of agent competence; this assumption fails when a skill's benefit depends on which agent executes it (skill-agent interaction), in which case u_k reflects the skill's average effect over the probe agent pool rather than a universal match. The coefficient c_a measures *agent execution competence* because each agent is observed across many skills, so under the same additive assumption c_a equals the agent's average log-odds contribution net of skill; this fails when an agent is probed on a skill-biased task subset, in which case c_a absorbs task-difficulty leakage. The re-ranked score u_k + c_{a_target} + w^T f(t) measures *expected task success for the target agent* because the additive model assumes the target agent's competence transfers from the probe pool via c_{a_target}; this fails when the target agent lies outside the probed competence tiers, in which case the score reflects extrapolated rather than observed competence. The Phase 2b interaction test bounds the first assumption empirically: if R2_interaction > 0.05, the target switches to the conditional effect u_k + i_{k,a_target}, and the transfer claim is validated by holding out one competence tier (e.g., Llama-3.1-70B) and checking that predicted rankings beat the main-effects model on that tier.

## Contribution

['A two-factor latent-variable estimator (CIRUS) that identifies intrinsic skill capability match separately from agent execution competence via a crossed skill-by-agent intervention design with a centering gauge, producing competence-adjusted skill utility scores.', "A re-ranking procedure that post-hoc corrects a Skill-Venus-style contrastive skill searcher's candidate ordering using the identified skill effect, without retraining the searcher.", 'An analysis of when trajectory-level utility supervision is non-identifiable under partial execution observation, and a probe-design recipe (stratified skill subset, minimum agent-tier count) that restores identifiability within a fixed intervention budget.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Skill-Venus trajectory-derived skill-search tasks (100K executable tasks, 2,000 held-out for evaluation) | Matched to the searcher we re-rank |
| Primary metric | Task success rate of target agent (binary, averaged over 2,000 held-out tasks) | Directly reflects retrieval utility claim |
| Secondary metric | Interaction variance explained (R2_interaction from Phase 2b) | Bounds the additive assumption |
| Baseline | Skill-Venus searcher (unmodified) | Isolates value of post-hoc competence correction |
| Baseline | Skill-Venus + raw success-rate re-rank | Tests whether disentanglement beats naive utility |
| Baseline | Random re-rank within top-N=20 candidates | Tests whether ordering signal is real |
| Baseline | Cost-matched Skill-Venus: searcher given 15,000 extra trajectory samples (same budget as CIRUS probing) | Isolates design from extra compute |
| Ablation-of-ours | CIRUS without c_a (skill effect only) | Isolates contribution of competence deconfounding |
| Ablation-of-ours | CIRUS with saturated interaction model (Phase 2b) vs. additive model | Tests whether interaction term improves transfer |

### Why this setup validates the claim

The central claim is that a skill's retrieval utility is confounded by which agent executed it, and that a crossed intervention design can separate intrinsic skill capability (u_k) from agent competence (c_a) to improve re-ranking for a target agent. The unmodified Skill-Venus baseline tests whether post-hoc correction adds anything beyond the contrastive searcher's own utility signal; if CIRUS beats it, the searcher's ranking is demonstrably confounded. The raw-success-rate re-rank baseline is the sharper test: it uses the same intervention log but without decomposition, so any gain of CIRUS over it is attributable specifically to disentangling u_k from c_a rather than to merely observing more outcomes. The random re-rank baseline confirms the top-N candidate set carries usable ordering signal at all. The cost-matched Skill-Venus baseline (given 15,000 extra trajectory samples) isolates the value of the crossed design from the value of additional probing compute. The no-c_a ablation tests the sub-claim that competence is the dominant confound: if removing c_a collapses the gain, the deconfounding story is supported. The interaction specification test (Phase 2b) empirically bounds the additive assumption: if R2_interaction > 0.05, the saturated model is used and the transfer claim is validated by holding out one competence tier. Task success rate is the right metric because it is the downstream quantity retrieval is supposed to serve, and it is sensitive to ordering within top-N precisely where the predicted confound bites.

### Expected outcome and causal chain

**vs. Skill-Venus searcher (unmodified)** — On a case where a strong agent's high success rate inflates a skill's trajectory-derived utility, the baseline ranks that skill highly for a weak target agent because its contrastive signal conflates skill quality with executor competence. Our method instead subtracts the executor's competence effect via c_a, so we expect a noticeable success-rate gain concentrated on tasks where the target agent is below the probe-pool mean competence, with parity on tasks where all agents perform similarly.

**vs. Skill-Venus + raw success-rate re-rank** — On a case where the intervention log is dominated by one high-competence probe agent, the raw re-rank reproduces the same confound because it averages outcomes without separating skill from agent. Our method instead fits the additive logistic model with a centering gauge, isolating u_k net of c_a, so we expect CIRUS to outperform the raw re-rank specifically on the subset of skills whose probe outcomes were agent-skewed, and to match it elsewhere.

**vs. Random re-rank within top-N candidates** — On a case where the searcher's top-N contains a mix of genuinely matched and merely popular skills, random re-ranking yields near-chance ordering and thus mediocre target-agent success. Our method instead orders by u_k + c_{a_target} + w^T f(t), exploiting the identified skill effect, so we expect a clear gap over random ordering that grows with the heterogeneity of candidate quality within top-N.

**vs. Cost-matched Skill-Venus (15,000 extra trajectory samples)** — On a case where the extra trajectory samples are drawn from the same skewed agent distribution as the original training data, the cost-matched baseline reinforces the confound rather than correcting it. Our method instead uses the same budget to construct a crossed design that separates u_k from c_a, so we expect CIRUS to outperform the cost-matched baseline specifically on tasks where the target agent's competence differs from the training agents', and to match it on tasks where all agents are equally competent.

**vs. CIRUS without c_a (skill effect only)** — On a case where agent competence varies widely across the probe pool, the no-c_a ablation attributes all variation to u_k, so a skill that succeeds only with strong agents receives an inflated u_k. Our method instead includes c_a, so we expect the full model to outperform the ablation on tasks where the target agent is below the probe-pool mean competence, and to match it on tasks where all agents perform similarly.

**vs. CIRUS with saturated interaction model (Phase 2b) vs. additive model** — On a case where R2_interaction > 0.05 (i.e., skill-agent interaction is non-negligible), the additive model's u_k is an average over the probe pool and misranks synergistic pairs. Our method instead uses the conditional effect u_k + i_{k,a_target}, so we expect the saturated model to outperform the additive model on the held-out competence tier, and to match it when R2_interaction <= 0.05.

### What would falsify this idea

If CIRUS's gain over the raw success-rate re-rank is uniform across agent-competence tiers rather than concentrated where probe-agent skew is largest, or if the no-c_a ablation matches full CIRUS, then the competence-deconfounding claim is wrong and the improvement comes from something other than the two-factor decomposition. Additionally, if the Phase 2b interaction test yields R2_interaction > 0.05 and the saturated model fails to improve transfer on the held-out tier, the additive identifiability claim is empirically rejected.

## References

1. Skill-Venus: Towards Agent-Oriented Skill Search
