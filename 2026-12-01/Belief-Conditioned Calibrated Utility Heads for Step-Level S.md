# Belief-Conditioned Calibrated Utility Heads for Step-Level Skill Search

## Motivation

Skill-Venus trains its skill searcher on queries statically extracted from offline trajectories, so its utility supervision is a fixed label attached to a query string rather than a function of the agent's evolving execution state; the searcher therefore cannot distinguish 'this skill helped when the sub-goal was X' from 'this skill helps now, given that the agent has already observed Y and its sub-goal has shifted.' ToolGen similarly collapses retrieval into generation with no notion of step-level uncertainty, and the knapsack composer of the NeurIPS 2025 work selects on modeled real-time utility but with no calibrated probability that the selected component will actually advance the current sub-goal. The structural root cause is that predicted skill utility is trained as a query-indexed point estimate, whereas the quantity a multi-step agent needs is a state-indexed probability whose meaning depends on what the agent currently believes about its sub-goal — a variable that is absent from every existing retrieval training signal.

## Key Insight

If skill-utility supervision is conditioned on an explicit, observation-updated sub-goal posterior and the utility head is trained with proper-scoring-rule calibration on held-out belief snapshots, then the output probability is monotone in the agent's actual chance of progress at that step, because the belief posterior is a sufficient statistic for the query-utility relationship within a step — a conditional-independence property that query-only searchers like Skill-Venus structurally cannot exploit.

## Method

**What it is.** BCCU (Belief-Conditioned Calibrated Utility) is a wrapper around Skill-Venus's contrastive skill searcher that adds (i) a step-level sub-goal posterior tracker maintained by the agent and (ii) a utility head that outputs a calibrated probability of skill-adoption-utility conditioned on that posterior. Inputs: the Skill-Venus candidate set, the agent's observation history, and the current step query. Outputs: a re-ranked candidate list with per-skill calibrated success probabilities and a scalar uncertainty used for search-trigger decisions.

**How it works.**

```pseudocode
# Offline: build belief-augmented supervision
for each trajectory tau in SkillVenus-100K:
    for each step t in tau:
        b_t = BeliefTracker.update(b_{t-1}, observation_t)   # see below
        q_t = SkillVenus.extract_query(tau, t)
        for skill s in candidates(q_t):
            y_ts = 1 if s adopted and utility(s, tau, t) > 0 else 0
        store (q_t, b_t, {s: y_ts}) with step id

# BeliefTracker: fixed, not learned
# b_t is a categorical distribution over K=8 sub-goal clusters
# obtained by: embed(observation history) -> kNN over K cluster centroids
#              -> softmax(-||e - c_k||^2 / T_b), T_b = 0.1
# updated by exponential smoothing: b_t = 0.7*b_{t-1} + 0.3*b_t_raw
# Cluster centroids are obtained by k-means (k=8) on the observation embeddings
# of the SkillVenus-100K training trajectories; the embedding is the frozen
# Skill-Venus observation encoder (same as used for queries).

# Utility head U_phi(q_t, b_t, s) -> p in [0,1]
#   = sigmoid( MLP( [enc(q_t) ; b_t ; enc(s)] ) )
#   enc = frozen Skill-Venus query/skill encoder
#   MLP: 2-layer, hidden size 256, GeLU activation, dropout 0.1

# Calibration training: two-term loss on held-out belief snapshots
L = BCE(U_phi(q_t, b_t, s), y_ts)
  + lambda * ECE_batch(U_phi, held_out_split)   # lambda = 0.5
# ECE_batch = |mean(p) - mean(y)| over B=32 bins, differentiable soft-binning
# plus post-hoc temperature T* fit on a disjoint 10% split via NLL
# Training: AdamW, lr=1e-4, batch size 64, 10 epochs, early stopping on
# validation ECE.

# Inference: on-demand search with uncertainty-triggered re-search
for step t:
    b_t = BeliefTracker.update(...)
    cands = SkillVenus.retrieve(q_t, top_n=50)
    p_s   = U_phi(q_t, b_t, s) for s in cands
    if max(p_s) < tau_low (=0.35):
        reformulate q_t from b_t and re-retrieve   # at most 2 retries
    rank by p_s, load top-1, execute, observe
```

**Why this design.** We condition the utility head on an explicit sub-goal posterior rather than letting the query encoder absorb state implicitly, because Skill-Venus's masked-contrastive query encoder is trained to make queries separable, not to preserve state information — appending belief features to the query embedding is the only place the state can enter without retraining the encoder, accepting the cost that the frozen encoder may discard state-relevant variance. We use a fixed kNN-over-centroids belief tracker rather than a learned recurrent belief model because a learned tracker would co-adapt with the utility head and make calibration unidentifiable (the head could compensate for tracker error), accepting the cost that the posterior is coarser than a learned one. We add a differentiable ECE penalty and post-hoc temperature scaling rather than training on BCE alone, because BCE-optimal heads are miscalibrated under class imbalance (skill adoption is rare), accepting the cost that the ECE penalty can slightly degrade ranking AUC. We trigger re-search on max-probability rather than always re-retrieving, because unconditional re-retrieval wastes budget and is what Skill-Venus already does; a domain expert would not describe this as a variant of Skill-Venus because Skill-Venus has no belief variable, no calibration loss, and no uncertainty-gated search — the load-bearing object (a calibrated probability over a state posterior) does not exist in that system.

**Why it measures what we claim.** The quantity `max_s p_s` measures the agent's probability that at least one retrievable skill advances its current sub-goal because the calibration assumption is that the belief posterior b_t is a sufficient statistic for the query-utility relationship within a step; this assumption fails when the observation embedding clusters two distinct sub-goals together (e.g., both require 'inspect file' as the next action but for different reasons), in which case `max_s p_s` reflects the average success rate over the conflated sub-goals rather than the current one. The quantity `ECE_batch(U_phi)` measures calibration of the utility head because the assumption is that the held-out belief snapshots are drawn from the same belief-trajectory distribution as deployment; this fails when deployment trajectories drift (new tools added to the library, new task domains), in which case ECE reflects in-distribution calibration and overstates deployment reliability. The quantity `y_ts` (adoption-and-positive-utility) measures step-level skill usefulness because the assumption is that adoption followed by positive downstream utility is a faithful label for 'this skill helped'; this fails when a skill is adopted for a reason unrelated to the sub-goal (e.g., forced by a tool-call constraint), in which case y_ts reflects compliance rather than usefulness. To make the sufficiency assumption explicit and testable, we add a conditional-independence check: on held-out data, we compute the mutual information between y_ts and q_t given b_t (using a binning estimator with 10 bins per variable) and report the violation rate; a high violation rate indicates that b_t is not sufficient. Additionally, we report ECE and adoption gain conditioned on within-cluster sub-goal entropy (computed from annotated sub-goal labels available in a 5K-trajectory subset) to show that the contribution is claimed only over steps where the posterior is discriminative.

## Contribution

(1) A belief-conditioned utility head with a two-term BCE + differentiable-ECE training objective and post-hoc temperature scaling, producing per-skill calibrated success probabilities conditioned on a fixed sub-goal posterior tracker. (2) A belief-augmented supervision construction that annotates Skill-Venus-style trajectory-extracted queries with per-step posterior snapshots, yielding a dataset on which query-only searchers are provably less informative than state-conditioned ones. (3) An uncertainty-gated re-search policy that uses the calibrated maximum probability as the trigger for query reformulation, replacing Skill-Venus's unconditional on-demand search.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Skill-Venus 100K task trajectories, held-out split (10% for test, 10% for calibration) | Matches baseline's training distribution; enables step-level labels |
| Primary metric | Expected calibration error (ECE) of per-skill utility | Directly tests the calibrated-probability claim |
| Secondary metric | Adoption rate (fraction of steps where adopted skill has positive utility) | Measures ranking quality |
| Secondary metric | Retrieval budget (number of retrievals per trajectory) | Measures efficiency of uncertainty gating |
| Baseline | Skill-Venus contrastive searcher | Tests whether belief conditioning adds anything |
| Baseline | Skill-Venus + unconditional re-retrieval | Tests whether uncertainty gating beats always-retrieving |
| Baseline | BCE-only utility head (no ECE, no temperature) | Tests whether calibration machinery is load-bearing |
| Ablation-of-ours | BCCU with belief vector zeroed out | Tests whether the sub-goal posterior carries signal |
| Ablation-of-ours | BCCU with belief vector replaced by query-only embedding (no state) | Tests whether state information is recoverable from query |
| Diagnostic | Conditional-independence test: mutual information between y_ts and q_t given b_t | Tests sufficiency of b_t |
| Diagnostic | ECE and adoption gain conditioned on within-cluster sub-goal entropy (on 5K annotated subset) | Tests where posterior is discriminative |

### Why this setup validates the claim

The central claim is that conditioning a utility head on an explicit sub-goal posterior, plus a calibration objective, yields per-skill probabilities that are both better-ranked and better-calibrated than what Skill-Venus's query encoder provides, and that these probabilities support uncertainty-gated search. The Skill-Venus contrastive searcher baseline tests the ranking sub-claim: if belief conditioning adds nothing, its top-n retrieval should match ours. The unconditional re-retrieval baseline tests the gating sub-claim: if always re-retrieving is as good, our uncertainty trigger is not doing work. The BCE-only head isolates the calibration sub-claim: if ECE and temperature scaling do not reduce calibration error, the calibration machinery is decoration. The zeroed-belief ablation is the sharpest test: it keeps the architecture and loss but removes the state variable, so any gap between it and full BCCU is attributable to the belief posterior itself. The query-only ablation tests whether the belief posterior adds information beyond the query encoder. The conditional-independence test directly checks the sufficiency assumption: if y_ts and q_t are not conditionally independent given b_t, then b_t is not a sufficient statistic and the calibrated probability may not be monotone in progress. The within-cluster entropy analysis shows whether the posterior is discriminative enough to support the claim. ECE is the right primary metric because the method's load-bearing output is a probability, not a ranking score; a method that ranks well but is miscalibrated cannot support a threshold-based re-search trigger, and ECE detects exactly that failure. Together these form a falsifiable design: each baseline or ablation removes one causal ingredient, so a gain that survives all of them is attributable to the full mechanism.

### Expected outcome and causal chain

**vs. Skill-Venus contrastive searcher** — On a case where the agent's sub-goal shifts mid-trajectory (say, from 'locate config file' to 'validate its schema') but the surface query wording stays similar, the baseline produces a candidate list dominated by skills that matched the earlier sub-goal because its encoder was trained for query separability, not state preservation. Our method instead re-ranks using the belief posterior, which has moved toward the validation cluster, so we expect a noticeable adoption-rate gap concentrated on mid-trajectory sub-goal-shift steps and near-parity on single-sub-goal tasks.

**vs. Skill-Venus + unconditional re-retrieval** — On a case where the first retrieval is already correct and the sub-goal is stable, the baseline produces redundant re-retrievals that consume budget and occasionally displace the correct skill with a noisier reformulation, because it has no signal for when searching is unnecessary. Our method instead keeps the original ranking when max p_s is high and only reformulates when the calibrated probability drops below the trigger, so we expect comparable success on stable steps but a clear budget-efficiency advantage and fewer regression errors on long stable stretches.

**vs. BCE-only utility head** — On a case where skill adoption is rare and the head is trained on imbalanced labels, the baseline produces overconfident probabilities on rarely-adopted skills because BCE alone drives the head toward the majority class without a calibration penalty. Our method instead applies the differentiable ECE term and post-hoc temperature scaling, so we expect a visibly lower ECE and a better-behaved threshold crossing near the re-search trigger, with ranking AUC roughly preserved rather than improved.

**vs. BCCU with belief vector zeroed out** — On steps where the sub-goal posterior is discriminative (low within-cluster entropy), the zeroed-belief variant cannot use state information and thus should have lower adoption rate and higher ECE, because it reduces to a query-only utility head. We expect the gap to be largest on mid-trajectory sub-goal-shift steps and negligible on steps where the query alone is sufficient.

**vs. BCCU with query-only embedding (no state)** — This ablation replaces the belief vector with a learned query embedding of the same dimension, trained jointly. If the belief posterior carries unique state information not recoverable from the query, this variant should underperform full BCCU on sub-goal-shift steps, confirming that the state variable is not redundant.

**Diagnostic: conditional-independence test** — We expect the mutual information between y_ts and q_t given b_t to be low (near zero) for most steps, supporting sufficiency, but we will report the violation rate and analyze cases with high violation (e.g., when two sub-goals map to the same cluster). If the violation rate is high (>10%), the sufficiency assumption is questionable and the calibrated probability may not be monotone in progress.

**Diagnostic: within-cluster sub-goal entropy** — We expect ECE and adoption gain to be better on steps with low within-cluster entropy (where the posterior is discriminative) and worse on high-entropy steps, indicating that the posterior's coarseness limits performance. This analysis will show that the contribution is concentrated where the posterior is informative.

### What would falsify this idea

If BCCU's calibration and adoption gains are uniform across all step types rather than concentrated on mid-trajectory sub-goal-shift steps and on rare-skill steps, then the belief posterior is not the causal ingredient and the central claim is wrong. Likewise, if the zeroed-belief ablation matches full BCCU on ECE and adoption rate, or if the conditional-independence test shows high violation, the sub-goal posterior carries no usable signal or is not sufficient.

## References

1. Skill-Venus: Towards Agent-Oriented Skill Search
