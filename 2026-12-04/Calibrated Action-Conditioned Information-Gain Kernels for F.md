# Calibrated Action-Conditioned Information-Gain Kernels for Frozen-VLM Active Perception

## Motivation

Frozen-VLM active-perception agents such as the one in 'Rethinking Active Perception with Passive VLMs' reach within 0.7–2.5 points of oracle-view accuracy by letting the model state needed evidence and predict what an action will reveal, but the action-selection step relies on an implicit salience/reveal heuristic: the predicted reveal is a verbal description with no calibrated probability over outcomes, so the agent cannot tell whether a predicted reveal is genuinely informative or merely plausible-sounding. The same structural gap recurs across the active-perception literature — GAP (Mind the GAP) selects glimpse locations by a learned salience prior, and PhysVLM-AVR selects actions via CoT-predicted information gain — because none of these systems converts an action-conditioned reveal prediction into a posterior over observation outcomes whose entropy reduction can be compared across candidate actions. The root cause is that the reveal prediction lives on the same verbal surface as the reasoning, so there is no separate quantity that can be calibrated against realized observations and no operator that guarantees belief updates are monotone as evidence accumulates.

## Key Insight

If the frozen VLM's verbal reveal prediction is projected through a calibration head trained on realized (action, observation) pairs into a proper distribution over observation outcomes, then expected entropy reduction computed on that distribution is a sufficient statistic for action informativeness, and sequential Bayesian updating on the same distribution yields a posterior that is monotone non-increasing in entropy under evidence integration — a property no implicit salience or verbal-reveal heuristic can establish because it has no likelihood model.

## Method

**What it is.** Calibrated Action-Conditioned Information-Gain Kernel (CAIG) wraps a frozen VLM active-perception agent. Inputs: current belief state (a text summary of observations so far), the question, and a candidate action set proposed by the frozen VLM. Outputs: a selected action and an updated belief. The frozen VLM is never fine-tuned; the only learned component is a small calibration head that maps the VLM's verbal reveal prediction for each candidate action into a categorical distribution over discretized observation outcomes.

**Load-bearing assumption (stated explicitly).** CAIG assumes that a small calibration head trained on realized (reveal-prediction-text, action, belief, outcome-bin) pairs can recover a well-calibrated action-conditioned distribution over observation outcomes from the frozen VLM's verbal reveal predictions, such that its expected entropy reduction is a sufficient statistic for action informativeness and ranks actions correctly. This assumption is load-bearing because the head's only input signal about what an action will reveal is the frozen VLM's verbal reveal text r_a; if that text is systematically uninformative or confidently wrong about the outcome, no calibration map from r_a to outcome bins can recover the true conditional distribution. To make this assumption testable rather than asserted, the head is given an outcome-grounded input channel independent of the verbal text: for each candidate action a, the head also receives the frozen VLM's hidden-state embedding of the anticipated view (the final-layer hidden vector produced when the VLM is prompted to describe the anticipated observation for a), denoted h_a. The head is therefore C_theta(embed(r_a), h_a, e_a, b_emb) -> logits over K outcome bins. Sufficiency is validated by reporting the head's held-out log-loss against an oracle outcome distribution on ESI-Bench; if the head's ranking of actions does not beat the raw verbal heuristic on held-out pairs, the contribution reduces to 'verbal heuristic + temperature scaling' and is reframed as a calibration diagnostic rather than a new selection mechanism.

**How it works.**

```pseudocode
# State: b = text belief summary, q = question, A = candidate actions from frozen VLM
# Calibration head C_theta: (embed(r_a), h_a, e_a, b_emb) -> logits over K outcome bins
# Head architecture: 2-layer MLP, hidden=256, GeLU activation, dropout=0.1
# K = 8 outcome bins (primary); K in {4,8,16,32} swept in ablation

phase 1 — propose:
  for each a in A:                       # |A| <= 6 candidate actions
      r_a = FrozenVLM.reveal_predict(b, q, a)   # verbal prediction of what a will reveal
      h_a = FrozenVLM.hidden_state(anticipate_view(b, q, a))  # final-layer hidden vector
      e_a = FrozenVLM.embed(a)                   # action embedding
  b_emb = FrozenVLM.embed(b)

phase 2 — calibrate:
  for each a in A:
      logits_a = C_theta(embed(r_a), h_a, e_a, b_emb)   # K=8 outcome bins
      p_a = softmax(logits_a / T)                  # T = 1.0 fixed, no temperature tuning
      H_a = -sum_k p_a[k] * log p_a[k]             # predictive entropy
      IG_a = H_prior(b) - H_a                       # expected entropy reduction
  # H_prior(b) is the calibration head's marginal over outcomes under a null action

phase 3 — select and update:
  a* = argmax_a IG_a
  o = execute(a*)                                  # real observation from environment
  bin(o) = discretize(o)                           # same K=8 binning
  # Bayesian update of belief summary via FrozenVLM conditioned on o
  b = FrozenVLM.update_belief(b, a*, o)
  # Log the pair (r_{a*}, h_{a*}, e_{a*}, b_emb, bin(o)) for calibration-head retraining

phase 4 — calibrate offline (every 200 collected pairs):
  minimize cross-entropy  L = -sum_i log p_{theta}[bin(o_i)]  over collected pairs
  with a monotonicity regularizer: for any two prefixes b1 subset b2 of the same
  trajectory, enforce H(p_{theta}(.|b2)) <= H(p_{theta}(.|b1)) + eps, eps = 0.05
  (implemented as a hinge penalty on entropy inversions across prefix pairs)
  # Prefix-pair construction pre-registered: for each trajectory of length L, all
  # pairs (b_t, b_{t+1}) for t=1..L-1 are included; no sampling or selection.

phase 5 — stop:
  if max_a IG_a < tau (tau = 0.1 nats) or budget exhausted: answer q from b
```

**Why this design.** We chose a separate calibration head over asking the frozen VLM to emit numerical probabilities directly because the frozen VLM's verbal probabilities are known to be poorly calibrated for outcome prediction (the same reason Kadavath-style confidence is not gateable), accepting the cost of a small amount of held-out interaction data to fit C_theta. We chose expected entropy reduction over a learned value head or a salience score because entropy reduction is computed from a proper distribution and is therefore comparable across heterogeneous action types (camera move vs. container open), accepting the cost that the K-bin discretization coarsens the outcome space. We chose a monotonicity hinge regularizer over a post-hoc calibration step (temperature scaling, isotonic regression) because post-hoc methods calibrate marginals but do not enforce that the posterior entropy is non-increasing as evidence accumulates, accepting the cost that the hinge is a soft constraint rather than a hard guarantee. We added the hidden-state input channel h_a to the head because the verbal reveal text alone may be uninformative or confidently wrong (the very failure the motivation attributes to the VLM), and calibration can only fix the mapping from a sufficient statistic to probabilities, not manufacture information absent from the input; the hidden-state channel provides an outcome-grounded signal independent of the verbal surface. A domain expert would not describe CAIG as a variant of the frozen-VLM evidence-anticipation loop in 'Rethinking Active Perception with Passive VLMs' because that method's action choice is a verbal heuristic inside the same VLM forward pass, whereas CAIG inserts a separately-fit likelihood model that the VLM cannot see and whose outputs drive selection — the VLM proposes, the kernel decides. Nor is it a variant of GAP's glimpse salience prior: GAP's prior is trained end-to-end for task accuracy, whereas CAIG's head is trained on realized outcome likelihoods and its selection criterion is an explicit information-theoretic functional.

**Why it measures what we claim.** The predictive entropy H_a measures action-conditioned information gain because the calibration head's softmax is trained by cross-entropy against realized outcome bins, which makes p_a an estimate of the true conditional outcome distribution under the assumption that the K-bin discretization preserves the outcome distinctions relevant to the question and that the head's inputs (r_a, h_a, e_a, b_emb) are sufficient statistics for the outcome; this assumption fails when an action reveals information that only matters jointly with a later action (e.g., a container is empty but its emptiness only matters after another container is opened), in which case H_a reflects marginal rather than conditional-on-future information and IG_a under-ranks that action. The monotonicity hinge measures belief consistency under sequential evidence integration because non-increasing predictive entropy across observation prefixes is equivalent to the posterior concentrating under Bayesian updating only under the assumption that observations are conditionally independent given the belief state; this assumption fails when two actions reveal correlated evidence (e.g., two cameras viewing the same occluder from similar angles), in which case the hinge enforces entropy non-increase that reflects redundancy rather than genuine belief refinement. The null-action marginal H_prior(b) measures the belief's current uncertainty because it is the head's prediction under an action that reveals nothing, under the assumption that the head generalizes to the null action from non-null training pairs; this assumption fails when the null action is out of the head's training distribution, in which case IG_a is offset by a constant and relative ranking across actions is preserved but the absolute threshold tau becomes miscalibrated.

## Contribution

(1) A calibrated action-conditioned information-gain kernel (CAIG) that converts a frozen VLM's verbal reveal predictions into proper outcome distributions and selects actions by expected entropy reduction, with a monotonicity hinge regularizer that penalizes entropy inversions across evidence prefixes. (2) The design principle that separating action proposal (frozen VLM) from action scoring (calibrated likelihood head) yields a selection criterion that is comparable across heterogeneous action types and whose calibration can be diagnosed independently of task accuracy. (3) An offline calibration protocol that fits the head on realized (reveal prediction, action, observation) triples collected during deployment, requiring no fine-tuning of the frozen VLM.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ESI-Bench (2,420 questions, 17 tasks) | Matches active-perception setting with oracle-view reference. |
| Dataset (transfer) | CLEVR-AVR (PhysVLM-AVR benchmark) | Tests head transfer across environments. |
| Primary metric | Task accuracy vs. oracle-view gap | Directly measures recovered missing evidence. |
| Secondary metric | Calibration ECE / Brier on held-out outcome bins | Tests head calibration against realized outcomes. |
| Secondary metric | Head held-out log-loss vs. oracle outcome distribution | Tests sufficiency of head inputs. |
| Baseline | Frozen VLM verbal heuristic (Rethinking) | Tests whether calibrated kernel beats verbal action choice. |
| Baseline | Strongest of five exploration baselines | Tests gain over non-VLM exploration strategies. |
| Baseline | GAP glimpse-salience prior | Tests whether outcome likelihood beats accuracy-trained salience. |
| Baseline | Verbal heuristic + temperature scaling | Tests whether head is more than reparameterized verbal probabilities. |
| Ablation-of-ours | CAIG minus monotonicity hinge | Isolates belief-consistency contribution to selection. |
| Ablation-of-ours | CAIG with max-probability selection (same head) | Isolates entropy-reduction criterion from head fit. |
| Ablation-of-ours | CAIG with learned value head (same inputs) | Tests whether entropy reduction is necessary ingredient. |
| Ablation-of-ours | CAIG with K in {4,8,16,32} | Tests discretization assumption. |
| Ablation-of-ours | CAIG with null-action head accuracy reported | Quantifies H_prior offset. |
| Ablation-of-ours | CAIG with two-step lookahead IG (joint-information variant) | Tests whether marginal-vs-conditional gap is empirically material. |
| Transfer | Single head across two frozen VLMs (Qwen3.8-27B, Muse Glimmer-30B) | Tests model-agnosticism of head. |

### Why this setup validates the claim

The central claim is that a separately-fit outcome likelihood model, driving action selection by explicit entropy reduction, recovers more missing evidence than verbal heuristics or salience priors. ESI-Bench is the right testbed because it supplies oracle-view accuracy as a ceiling, so every method's deficit is measurable as a gap to that ceiling rather than as an absolute score. The frozen-VLM verbal-heuristic baseline tests the sub-claim that calibration, not additional VLM reasoning, is the bottleneck: if CAIG beats it, the gain comes from the kernel's proper distribution, not from better prompting. The exploration baselines test the sub-claim that information-theoretic selection beats non-model-based strategies. GAP tests the sub-claim that training on realized outcome likelihoods beats training on task accuracy, since GAP's prior is end-to-end task-trained. The verbal-heuristic-plus-temperature-scaling baseline tests whether the head is merely a reparameterization of the VLM's verbal probabilities. The max-probability and learned-value-head ablations test whether entropy reduction is the necessary ingredient versus any selection rule on the same head. The K-sweep tests the discretization assumption. The null-action accuracy report quantifies the H_prior offset. The two-step lookahead IG variant tests whether the marginal-vs-conditional gap is empirically material. The cross-VLM and cross-environment transfer tests whether a single head is model-agnostic and environment-agnostic. The monotonicity-hinge ablation isolates whether the belief-consistency mechanism contributes beyond cross-entropy alone. Accuracy-to-oracle gap is the right metric because it is sensitive to the predicted effect—closing the evidence-acquisition deficit—while being insensitive to answer-formatting noise that would inflate raw accuracy differences. Calibration ECE/Brier and held-out log-loss are the right secondary metrics because they directly measure whether the head's distribution is a proper likelihood model, which is the load-bearing assumption.

### Expected outcome and causal chain

**vs. Frozen VLM verbal heuristic (Rethinking)** — On a case where two candidate actions both sound plausible in the VLM's reveal narrative (open the left drawer vs. the right drawer), the baseline picks by verbal plausibility and often opens the drawer already implied by the question's phrasing, because its action choice is a heuristic inside the same forward pass with no likelihood model. Our method instead scores each candidate by calibrated entropy reduction, so the drawer whose outcome distribution is genuinely more uncertain gets selected, because the head was fit on realized outcome bins. We expect a noticeable accuracy gap concentrated on questions with multiple plausible-but-redundant actions, with near-parity on single-candidate questions.

**vs. Strongest of five exploration baselines** — On a case requiring several sequential acquisitions before the answer is determinable, the exploration baseline follows a fixed or task-agnostic policy and wastes budget re-viewing already-resolved regions, because it has no belief-conditioned uncertainty estimate. Our method instead recomputes H_prior(b) and per-action IG at each step, so actions that resolve already-settled uncertainty are down-ranked. We expect CAIG to match the baseline on easy single-step questions but pull ahead on multi-step questions where information-gathering efficiency matters, mirroring the held-out-scene gap pattern reported for frozen VLMs over exploration baselines.

**vs. GAP glimpse-salience prior** — On a case where the salient region is visually distinctive but uninformative for the question (a bright object unrelated to the queried relation), the baseline fixates there because its prior is trained end-to-end for task accuracy and conflates salience with relevance. Our method instead selects by predicted outcome entropy, so a visually dull but question-relevant container outranks the salient distractor, because the head models outcome likelihoods rather than attention. We expect a gap on questions where salient and informative regions diverge, and parity where they coincide.

**vs. Verbal heuristic + temperature scaling** — On a case where the VLM's verbal probability is confidently wrong, the temperature-scaled baseline inherits the ranking error because temperature scaling fixes marginal calibration but cannot recover information the representation lacks. Our method instead conditions on the hidden-state embedding h_a, which provides an outcome-grounded signal independent of the verbal text. We expect CAIG to beat this baseline on held-out log-loss and on accuracy for cases where verbal confidence is miscalibrated, with parity where verbal confidence is already well-calibrated.

**vs. CAIG with max-probability selection (same head)** — On a case where two actions have similar max probability but different entropy, max-probability selection cannot distinguish them, whereas entropy reduction can. We expect entropy selection to outperform max-probability selection on multi-step questions where uncertainty reduction matters, with parity on single-step questions.

**vs. CAIG with learned value head (same inputs)** — On a case where the value head is trained on task accuracy, it may conflate salience with relevance similarly to GAP. We expect entropy reduction to outperform the value head on questions where salient and informative regions diverge, with parity where they coincide.

**vs. CAIG with K in {4,8,16,32}** — We expect accuracy-vs-oracle gap to improve as K increases from 4 to 8, plateau or slightly degrade at 16 and 32 due to data sparsity per bin, identifying K=8 as the primary operating point.

**vs. CAIG with null-action head accuracy reported** — We expect null-action head accuracy to be lower than non-null accuracy, quantifying the H_prior offset; relative ranking across actions should be preserved, but absolute tau may need adjustment.

**vs. CAIG with two-step lookahead IG** — On cases where an action's value is only realized jointly with a later action (empty container), we expect two-step lookahead to outperform one-step IG, testing whether the marginal-vs-conditional gap is empirically material.

**vs. Transfer across two frozen VLMs and two environments** — We expect a single head to transfer with modest degradation, demonstrating model-agnosticism and environment-agnosticism, substantiating the 'recurs across the literature' motivation.

### What would falsify this idea

If CAIG's gain over the verbal-heuristic baseline is uniform across all subsets rather than concentrated on multi-plausible-action and salient-informative-divergence cases, then the calibration head is not the causal driver and the central claim fails. Likewise, if removing the monotonicity hinge changes nothing on multi-step questions, the belief-consistency mechanism is inert; and if the head's held-out log-loss does not beat the verbal heuristic plus temperature scaling, the contribution reduces to a calibration diagnostic rather than a new selection mechanism.

## References

1. Rethinking Active Perception with Passive VLMs
