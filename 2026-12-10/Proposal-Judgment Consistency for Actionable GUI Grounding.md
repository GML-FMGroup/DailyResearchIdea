# Proposal-Judgment Consistency for Actionable GUI Grounding

## Motivation

Existing GUI grounding systems model proposal and judgment as independent scoring functions: GUI-Actor (E2, E9) proposes action regions via an attention head and then filters them with a separately trained verifier, while ClickWise (E5, E11) demonstrates that GUI-specialized models reject many of their own clicks on Blocked or Disabled targets when asked to judge them. This structural independence means a model can propose a region that its own judge would reject, and ClickWise's training-free Ground-then-Judge only patches the symptom at inference without changing the underlying coupling. The field therefore lacks a formal invariant ensuring that what the proposer outputs is exactly what the judge deems actionable.

## Key Insight

A single shared scorer that produces both the proposal ranking and the refusal signal, trained under a consistency loss that penalizes any proposed region the same scorer would reject, makes proposal and judgment identical by construction rather than by post-hoc filtering.

## Method

```pseudocode
# PAC-Ground: Proposal-Actionability Consistent Grounding
# Inputs: screenshot S, instruction T, candidate regions R = {r_1..r_k} from GUI-Actor-style attention head
# Outputs: ranked actionable regions A, refusal flag f

1. Encode S, T with frozen VLM backbone -> visual patch tokens V, text tokens X
2. Action head H (from GUI-Actor) produces k=5 candidate regions R = H(V, X) with raw scores s_i
3. Shared scorer G (2-layer MLP, hidden=256, GeLU, over [pooled region feature (1024-d); instruction embedding (1024-d)]) computes:
     a_i = G(r_i)  # actionability logit for region r_i
     p_i = sigmoid(a_i)  # calibrated actionability probability
4. Proposal ranking uses the SAME a_i: score(r_i) = a_i  (no separate verifier)
5. At inference: A = {r_i : p_i >= tau}, tau=0.5; if A empty -> refuse (f=1)
6. Training loss:
     L_ground = cross-entropy(score(r_i), ground-truth region)
     L_action = BCE(p_i, y_i) where y_i=1 if region is visible, reachable, enabled
     L_consist = mean_i [ max(0, a_i - a_j) * 1(p_i < tau and p_j >= tau) ]  # penalize proposed-but-rejected on the SAME a_i scale
     L_total = L_ground + lambda1*L_action + lambda2*L_consist, lambda1=1.0, lambda2=0.5
```

**Why this design** — We chose to collapse GUI-Actor's separate verifier and ClickWise's judge into a single shared scorer G rather than keeping two modules glued by a router, because a two-module design would leave the proposal-judgment gap structurally intact and only move it to the router's decision boundary (the exact anti-pattern of controller-mediated cooperation). We chose a consistency loss that explicitly penalizes top-ranked regions with low actionability scores over a post-hoc rejection step, because post-hoc filtering (as in Ground-then-Judge) cannot change the proposer's behavior and inherits the same biases ClickWise identifies; the cost is that training requires actionability labels for candidate regions, which we obtain by augmenting ClickWise-style annotations with synthetic Blocked/Disabled states. We chose a shared 2-layer MLP over a full VLM fine-tune because GUI-Actor shows that a lightweight head (~100M params) can match larger models when the backbone is frozen, accepting that the scorer's capacity is bounded by the pooled region feature quality. We set tau=0.5 as a fixed threshold rather than tuning it per benchmark, accepting a possible accuracy-refusal trade-off in exchange for a single calibrated decision surface that is identical at training and inference.

**Why it measures what we claim** — The shared scorer's actionability logit a_i measures the motivation-level concept of "actionability" because we assume that the pooled region feature plus instruction embedding is a sufficient statistic for whether a region is visible, reachable, and enabled; this assumption fails when occlusion or dialog state is not captured in the region crop, in which case a_i reflects visual salience rather than true actionability. The consistency loss L_consist measures the motivation-level concept of "proposal-judgment consistency" because we assume that any region the proposer ranks above the judge's threshold must also pass the judge's actionability threshold; this assumption fails when the ranking score and actionability score diverge due to distribution shift between training and test screenshots, in which case L_consist penalizes valid proposals rather than closing the gap. The refusal flag f measures "when not to click" because we assume that an empty actionable set after thresholding is equivalent to a non-actionable instruction; this assumption fails when the instruction is ambiguous rather than blocked, in which case f reflects model uncertainty rather than target absence.

## Contribution

["A shared proposal-judgment scorer (PAC-Ground) that replaces GUI-Actor's independent verifier and ClickWise's separate judge with a single calibrated actionability function, enforcing proposal-judgment consistency by construction rather than by post-hoc filtering.", 'A consistency training loss that penalizes any candidate region the proposer ranks highly but the shared scorer deems non-actionable, providing a direct training signal for the self-consistency gap identified by ClickWise.', "An inference procedure that routes the action head's top-k regions through the same calibrated scorer that produces the refusal signal, yielding a single decision surface for both clicking and refusing."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ClickWise (Missing/Blocked/Disabled splits) | Directly tests actionability refusal, not just localization |
| Primary metric | Mean of click accuracy and refusal rate | Single scalar capturing both click and refuse correctness |
| Baseline | GUI-Actor (proposer only, no judge) | Tests whether shared scorer adds over raw proposal ranking |
| Baseline | Ground-then-Judge (training-free) | Tests whether consistency loss beats post-hoc filtering |
| Baseline | Direct grounding (GUI-specialized models) | Tests whether our method closes the proposal-judgment gap |
| Ablation-of-ours | PAC-Ground w/o L_consist | Isolates whether consistency loss drives the predicted gain |
| Ablation-of-ours | PAC-Ground w/o L_action | Isolates whether actionability supervision alone drives gain |

### Why this setup validates the claim

The central claim is that collapsing proposal and judgment into one shared scorer, reinforced by a consistency loss, closes the proposal-judgment gap ClickWise identifies — models propose regions they would themselves reject as non-actionable. ClickWise is the right dataset because it is the only benchmark that separates Missing from Blocked/Disabled refusal, so a method that merely learns "target absent" cannot fake success. The primary metric — the average of click accuracy and mean refusal rate — is deliberately chosen because it forces a single trade-off surface: a method can only raise it by both clicking actionable targets and refusing non-actionable ones, which is exactly the joint behavior our shared scorer claims to produce. GUI-Actor isolates the value of the scorer over raw proposal ranking; Ground-then-Judge isolates the value of training-time consistency over inference-time filtering; direct grounding establishes the gap we claim to close. The no-L_consist ablation is the load-bearing test: if the consistency loss is what closes the gap, removing it should restore the baseline's proposal-judgment divergence even with the shared scorer present. The no-L_action ablation further isolates whether the consistency term, not plain actionability supervision, drives the Blocked/Disabled gain.

### Expected outcome and causal chain

**vs. GUI-Actor (proposer only)** — On a Blocked instance where a dialog occludes the target, GUI-Actor's action head still ranks the occluded region highly because its score s_i reflects visual-semantic match to the instruction, not reachability, so it clicks the blocked target. Our method instead routes that same region through the shared scorer G, whose actionability logit a_i was trained on augmented Blocked/Disabled labels, and the region falls below tau, triggering refusal. We expect a concentrated gap on Blocked and Disabled subsets with near-parity on Missing and plain actionable subsets, since Missing is already handled by localization failure.

**vs. Ground-then-Judge (training-free)** — On a Disabled button that looks visually identical to an enabled one, Ground-then-Judge first commits to the top proposal and only then asks a judge to veto it; because the proposer's ranking is unchanged, the judge inherits the same salience bias and the veto fires inconsistently, so click accuracy and refusal rate trade off rather than both rising. Our method instead uses the same a_i for ranking and for refusal, so a low-actionability region never becomes the top proposal in the first place, and L_consist penalizes exactly the propose-then-reject pattern. We expect our method to raise the combined metric beyond Ground-then-Judge's reported jump, with the gain concentrated on Blocked/Disabled rather than Missing.

**vs. Direct grounding (GUI-specialized models)** — On a visible-but-blocked target, GUI-specialized models refuse at most a small fraction of Blocked/Disabled instructions because their training never supervised actionability, so they click through dialogs. Our method instead supplies explicit actionability supervision via L_action on synthetic Blocked/Disabled states, making refusal a learned decision rather than an emergent one. We expect a large refusal-rate gap on Blocked/Disabled with comparable click accuracy on actionable targets, i.e. the gap is in the refusal axis, not the localization axis.

### What would falsify this idea

If the ablation without L_consist matches the full model on Blocked/Disabled refusal and combined metric, then the consistency loss is not what closes the proposal-judgment gap and the shared scorer alone suffices — contradicting the central claim. Equally falsifying: if our gain over Ground-then-Judge is uniform across Missing, Blocked, and Disabled rather than concentrated on Blocked/Disabled, the improvement is a generic effect, not the predicted actionability mechanism.

## References

1. ClickWise: From Target Presence to Actionability in GUI Grounding
