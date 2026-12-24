# Contestation-Aware Calibration for Medical Deep-Research Agents

## Motivation

Deep-research medical agents such as Ichnia (E2) select SFT and RL trajectories using point accuracy and evidence support, which structurally cannot distinguish a confidently supported wrong answer from a correctly supported one when clinical ground truth is contested or multi-valued. The same failure surfaces in benchmark and evaluation practice: MediConfusion (E5) shows all tested medical MLLMs fall below random guessing when vision evidence is ambiguous, and Ichnia's own selection criterion treats evidence support and factual accuracy as if they implied a single reference. The root cause is an objective-level mismatch: a scalar correctness reward collapses a distribution over admissible answers into one label, so evidence-grounded reasoning under genuine disagreement receives no gradient signal.

## Key Insight

If the agent's reported answer distribution is scored against an expert-annotated distribution over admissible answers using a proper scoring rule that is strictly minimized by the true conditional distribution, then calibrated support becomes the reward, and a confidently supported wrong answer is penalized in proportion to its deviation from the adjudicated posterior rather than being rewarded for internal consistency alone.

## Method

**What it is.** Contestation-Aware Calibration (CAC) is a reward-and-evaluation layer for medical deep-research agents. Its inputs are a multi-step research trajectory containing a structured evidence graph G (nodes: retrieved passages with source metadata; edges: support/conflict relations) and an expert-annotated answer distribution q over an answer set A (elicited as independent expert judgments with adjudication notes). Its outputs are (i) a calibrated answer posterior p_theta(a | G, q_elicitation) emitted by the agent, (ii) a trajectory selection score used for SFT filtering and RL reward shaping, and (iii) calibration metrics (Brier, ECE) reported against q.

**Load-bearing assumption (stated explicitly).** CAC assumes that the elicited expert distribution q over A is a valid estimate of the true conditional posterior over all clinically admissible answers, so that Brier(p_theta, q) is minimized exactly when the agent reports the correct calibrated uncertainty. This assumption is load-bearing because the entire reward, the SFT median filter, the GRPO terminal reward, and the primary metric all inherit q as ground truth. It fails when annotators share a systematic bias or when A omits a clinically admissible option; in that case q is not a noise term but a coherent wrong gradient. To make the assumption checkable rather than assumed, CAC treats q as a noisy estimate of the target distribution and scores against a distribution over plausible reference distributions rather than against the raw empirical frequency (see Phase 2), and defines the contested subset by annotator disagreement structure rather than by a threshold on q (see Phase 4).

**How it works.**

```pseudocode
INPUT: trajectory tau = (queries, retrieved passages, evidence graph G, candidate answers C)
INPUT: expert answer distribution q over A (K independent annotators; q(a) = fraction assigning a)
INPUT: per-annotator judgments y_1..y_K and adjudication notes; answer set A augmented with
       an explicit 'unlisted admissible answer' mass and an annotator-bias/abstention channel
HYPER: beta = 0.5 (evidence-support weight), lambda = 0.1 (conflict-consistency penalty),
       T = 0.7 (temperature for evidence-conditioned logits), N_elicit = 5 (annotators),
       alpha_0 = 1.0 (Dirichlet prior pseudo-count per answer), M = 64 (posterior draws),
       H_contested = 0.5 (normalized entropy threshold for contested subset)

PHASE 1 - Evidence-grounded posterior construction
  for each candidate answer a in C:
      s(a) = sum over supporting passages e in G of w(e) * entail(e, a)
             - sum over conflicting passages e' in G of w(e') * contradict(e', a)
      # w(e) = source authority * recency decay; entail/contradict from a fixed NLI scorer
  logits(a) = s(a) / T
  p_theta(a) = softmax_a(logits(a))            # agent's reported posterior

PHASE 2 - Contestation-aware scoring (proper scoring rule)
  # q is a K-annotator empirical frequency; treat it as a noisy estimate of the target.
  # Build a distribution over plausible reference distributions:
  #   q_m ~ Dirichlet(alpha_0 + K * q) for m = 1..M, with the 'unlisted admissible answer'
  #   mass and annotator-bias/abstention channel included as explicit categories in A.
  # Score with a proper rule averaged over posterior draws (Brier/CRPS on the predictive mixture):
  Brier(p_theta, q) = (1/M) * sum_{m=1..M} sum_a (p_theta(a) - q_m(a))^2
  # conflict-consistency: does p_theta concentrate on answers whose support
  # survives the conflict edges in G?
  conflict_penalty = lambda * sum_a p_theta(a) * (1 - support_survival(a, G))
  reward(tau) = -Brier(p_theta, q) - conflict_penalty

PHASE 3 - Trajectory selection for SFT + RL
  # SFT: keep trajectories with reward above the empirical median of the batch
  # RL: use reward(tau) as the terminal reward in GRPO; no point-accuracy term
  select tau for SFT if reward(tau) >= median_batch(reward)
  update policy with GRPO using reward(tau) as outcome reward

PHASE 4 - Evaluation
  report Brier(p_theta, q), ECE(p_theta, q), and a contested-subset
  Brier restricted to questions where the annotator disagreement structure is high:
  # contested subset defined by entropy of individual judgments (normalized entropy > H_contested)
  # or presence of adjudication notes, NOT by max_a q(a) < 0.8, so the filter does not depend
  # on the same q it is meant to validate
```

**Why this design.** We chose a proper scoring rule (Brier) over a point-accuracy reward because Brier is strictly proper: its unique minimizer is the true conditional distribution, so the agent is rewarded for reporting the adjudicated uncertainty rather than for guessing the modal answer; the cost is that the reward is denser and noisier than binary correctness and requires expert distributions that are expensive to elicit. We chose to elicit q from K independent annotators and adjudicate disagreements rather than using a single reference answer because a single label cannot represent contested ground truth, accepting the cost of annotation overhead and inter-annotator variance. We chose to fold conflict edges in G into the reward via a survival penalty rather than relying only on the Brier term because Brier alone is silent about whether the posterior's support is evidence-grounded; the cost is an extra hyperparameter lambda that must be tuned per domain. We chose to score against a Dirichlet posterior over reference distributions rather than the raw K-annotator frequency because K=5 gives sampling noise of std ~0.22 at p=0.5, which would make the Brier minimizer a noisy target; the cost is M=64 posterior draws per trajectory and an explicit 'unlisted admissible answer' category. This is not a variant of Search-R1's outcome-correctness reward or of FLARE's confidence-triggered retrieval: Search-R1's reward is a scalar exact-match signal that has no representation of a multi-valued reference, and FLARE uses a single-model confidence threshold to decide when to retrieve, whereas CAC replaces the reward surface itself with a distributional target and never uses raw log-probability as a gating signal.

**Why it measures what we claim.** The Brier score Brier(p_theta, q) measures calibrated support for the adjudicated answer distribution because the assumption that the elicited expert distribution q is a valid estimate of the true conditional posterior over admissible answers makes the proper scoring rule's minimizer equal to that posterior; this assumption fails when annotators share a systematic bias or when the answer set A omits a clinically admissible option, in which case the Brier score reflects agreement with a biased or incomplete reference rather than genuine calibration. The Dirichlet posterior over q_m and the explicit 'unlisted admissible answer' mass make this assumption checkable: if the unlisted mass is large or the posterior draws are wide, the target is uncertain and the Brier score is correspondingly less informative. The conflict-survival penalty measures evidence-groundedness of the posterior because the assumption that the NLI scorer's entail/contradict labels on graph edges are accurate makes survival equivalent to support that survives conflicting evidence; this assumption fails on negation-heavy or hedged clinical text, in which case the penalty reflects NLI error rather than true evidential support. The contested-subset Brier measures performance specifically under genuine disagreement because the assumption that high normalized entropy of individual judgments (or presence of adjudication notes) identifies contested items makes the subset a valid filter; this assumption fails when annotators agree on a wrong answer, in which case the subset excludes exactly the confidently-wrong cases the method is meant to catch — which is why the filter is defined by disagreement structure rather than by max_a q(a) < 0.8.

## Contribution

(1) Contestation-Aware Calibration (CAC), a trajectory-selection and reward layer that represents contested medical ground truth as an expert-annotated answer distribution and scores agent posteriors with a proper scoring rule plus an evidence-conflict survival penalty. (2) A design principle: replacing point-accuracy trajectory selection with a strictly proper distributional reward makes confidently supported wrong answers distinguishable from correctly supported ones under contested evidence, because the reward's minimizer is the adjudicated posterior rather than the modal label. (3) A contested-subset evaluation protocol (restricting Brier/ECE to items with max_a q(a) < 0.8) that exposes calibration failures hidden by aggregate accuracy on medical QA benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Ichnia-med deep-research trajectories, expert-annotated contested subset (200-300 items pilot) | Matches medical evidence-synthesis agent and multi-valued ground truth |
| Dataset | MedQA / MedMCQA multiple-choice medical QA | Tests calibration transfer to a second medical QA setting |
| Dataset | Free-text medical evidence-synthesis task | Tests calibration transfer to open-ended synthesis |
| Primary metric | Brier score against elicited expert distribution q (averaged over M=64 Dirichlet posterior draws) | Proper scoring rule uniquely rewards calibrated posteriors |
| Secondary metric | ECE, contested-subset Brier (contested defined by normalized entropy of individual judgments > 0.5 or adjudication notes present) | Measures calibration and disagreement-specific performance |
| Baseline | Ichnia-med | Same medical deep-research agent, point-accuracy reward only |
| Baseline | Search-R1 | RL with exact-match outcome reward, no distributional target |
| Baseline | Cascaded LLM deferral policy | Confidence-threshold abstention, no evidence-graph reward |
| Baseline | Label-smoothed / soft cross-entropy on the same elicited q | Tests whether gain comes from proper-scoring-rule structure vs multi-valued labels |
| Ablation-of-ours | CAC without conflict-survival penalty | Isolates evidence-grounding term from Brier term |
| Ablation-of-ours | CAC with raw K-annotator frequency q (no Dirichlet posterior) | Isolates the effect of the noisy-target repair |
| Validation | NLI scorer entailment/contradiction accuracy on held-out expert-labeled clinical passages | Checks the assumption behind support_survival |
| Validation | Correlation of support_survival(a, G) with expert evidential-support judgments | Checks the proxy against expert judgment |

### Why this setup validates the claim

The design makes the central claim falsifiable by holding the agent and data fixed while varying only the reward surface. Ichnia-med tests whether replacing point-accuracy with a distributional target improves calibration on the same medical deep-research agent; Search-R1 tests whether a scalar exact-match reward can represent multi-valued contested ground truth; the cascaded deferral baseline tests whether confidence-gated abstention substitutes for evidence-graph-aware scoring. The label-smoothed / soft cross-entropy baseline on the same elicited q tests whether the gain comes from the proper-scoring-rule structure rather than merely from having multi-valued labels. The ablation isolates the conflict-survival penalty, so any gain can be attributed to evidence-groundedness rather than the Brier term alone; the raw-frequency ablation isolates the effect of the Dirichlet posterior repair. Brier is the right primary metric because it is strictly proper: only a posterior matching the adjudicated distribution minimizes it, so improvement cannot be produced by sharper but miscalibrated guessing. The contested subset, defined by annotator disagreement structure rather than by a threshold on q, is where the predicted mechanism should concentrate its effect, making the test diagnostic rather than merely comparative. The NLI validation and support-survival correlation check the two proxy assumptions that carry the central claim.

### Expected outcome and causal chain

**vs. Ichnia-med** — On a case where retrieved literature conflicts and experts split across two clinically admissible answers, Ichnia-med produces a confident single answer because its outcome reward rewards the modal label and has no representation of a multi-valued reference. Our method instead emits a posterior spread across both answers because Brier is minimized by matching the elicited distribution q, so we expect a clear Brier and ECE gap concentrated on contested items with near-parity on uncontested ones.

**vs. Search-R1** — On a case where the correct answer is a hedged recommendation rather than an exact string, Search-R1 receives a scalar exact-match signal and cannot distinguish a well-calibrated uncertain answer from a wrong confident one, so it over-concentrates on a guessed span. Our method instead scores the full distribution against q and penalizes support that does not survive conflict edges, so we expect lower contested-subset Brier and fewer confidently-wrong answers.

**vs. Cascaded LLM deferral policy** — On a case where the base model is confident but its supporting passage is contradicted by a newer source, the cascade accepts the base answer because its deferral rule reads raw confidence and never inspects conflict edges. Our method instead down-weights support that fails survival in G, so we expect the cascade to abstain or err on exactly these high-confidence conflict cases while our method stays calibrated, yielding a gap on the conflict-heavy subset.

**vs. Label-smoothed / soft cross-entropy on the same elicited q** — On a contested item, label smoothing spreads mass uniformly over all labels while soft cross-entropy on q still optimizes a point target; neither is a proper scoring rule against the adjudicated distribution. Our method scores against the Dirichlet posterior over q_m, so we expect the label-smoothed baseline to trail on contested-subset Brier and ECE, showing the gain comes from the proper-scoring-rule structure rather than from multi-valued labels alone.

**vs. CAC without conflict-survival penalty** — On a case where the posterior matches q but concentrates on answers whose support is contradicted, the ablated variant scores well on Brier while remaining ungrounded. Our full method penalizes that concentration, so we expect the ablation to match us on Brier but trail on evidence-groundedness of selected trajectories.

**vs. CAC with raw K-annotator frequency q** — On a contested item with K=5 annotators, the raw frequency has sampling noise of std ~0.22 at p=0.5, so the Brier minimizer is a noisy target. Our Dirichlet-posterior version averages over M=64 draws and includes an explicit unlisted-answer mass, so we expect lower variance in the reward and a smaller Brier gap to expert adjudication on contested items.

### What would falsify this idea

If the Brier gain over Ichnia-med and Search-R1 is uniform across contested and uncontested subsets rather than concentrated on the contested subset, the distributional-target mechanism is not what produces the improvement. If the conflict-survival ablation matches the full method everywhere, the evidence-graph penalty is inert and the central claim about evidence-grounded calibration is wrong. If the NLI validation shows low entailment/contradiction accuracy on clinical passages or support_survival does not correlate with expert evidential-support judgments, the conflict-survival proxy is not measuring what it claims.

## References

1. Ichnia: From General to Medical Deep Research
2. Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
3. MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent
4. HybridFlow: A Flexible and Efficient RLHF Framework
5. Active Retrieval Augmented Generation
