# Calibrating Silent Review Findings via PR Revision Trajectories

## Motivation

Automated code review training is bottlenecked by verification completeness: LegoReview's binary PR-history oracle labels only findings that received explicit accept/fix/withdraw/reject actions, leaving the silent residual unlabeled, so reviewers are trained on a biased subset of the finding distribution rather than the full one. This is not a data-cleaning nuisance but a structural ceiling — the oracle's label set is defined by observable reviewer actions, and silence is precisely the case where the action channel carries no information, so no amount of additional PR scraping can recover labels for the silent set under the binary oracle. The field's trajectory toward scaling review data (168k tasks, 60k trajectories in LegoReview) therefore hits diminishing returns exactly where the residual is largest.

## Key Insight

Silence is not absence of signal but a censored observation of a latent finding-validity variable, and the revision diff that follows a silent finding is a partial-identification instrument for that latent variable: if the flagged code region is edited in a way that removes the pattern the finding described, the finding was correct even without an explicit accept, and this diff-based instrument is conditionally independent of the discussion-sentiment channel given the finding's code span, so the two channels jointly pin down a graded label where neither alone can.

## Method

## Calibration of Silent Findings (CSF)

**(A) What it is.** CSF takes as input a set of review findings from merged PRs that received no explicit accept/fix/withdraw/reject action (the silent set), together with each finding's code span, the PR's post-finding revision diffs, and the surrounding discussion thread. It outputs, per silent finding, a graded confidence label in {0.0, 0.25, 0.5, 0.75, 1.0} plus a calibrated verifier that predicts this label from the finding text and code context, trained with a censoring-aware loss.

**(B) How it works.**

```pseudocode
# Phase 1: span-localized revision instrumentation with churn-attribution control
for finding f in silent_set:
    span = locate_code_span(f)              # AST node set cited by finding
    diffs = post_finding_diffs(f.pr)        # commits after f.timestamp
    edit_events = []
    for d in diffs:
        touched = ast_nodes_changed(d)
        if span.intersects(touched):
            # churn-attribution control: classify commit type
            commit_type = classify_commit(d)  # {formatter, refactor, dependency, merge, feature, fix}
            if commit_type in {formatter, refactor, dependency, merge}:
                continue  # exclude non-attributable churn
            # require edit to be sole change to cited span (no other cited spans touched)
            if len(span.intersection_size(touched)) > 0 and not touches_other_cited_spans(d, f):
                edit_events.append((d, span.intersection_size(touched)))
    f.revised = (len(edit_events) > 0)
    f.revision_removes_pattern = pattern_removed(f, edit_events)  # AST-level check

# Phase 2: two-channel weak-label construction with estimated reliability
for f in silent_set:
    # Channel A: revision instrument (diff) — treated as noisy measurement, not hard label
    a_raw = 1.0 if f.revision_removes_pattern else (0.25 if f.revised else 0.0)
    # Estimate channel reliability on explicit-action held-out set (see Phase 2b)
    a = a_raw  # point estimate; reliability propagated via measurement-error term below
    # Channel B: discussion sentiment toward the finding
    b = sentiment_score(f.thread, target=f)   # in [-1, 1], from thread replies
    b_norm = (b + 1) / 2
    # Conditional independence assumption: A ⟂ B | code_span
    # Combine via log-odds pooling with span-conditioned weights fitted on explicit set
    w_a, w_b = span_conditioned_weights(f.code_span)  # fitted on explicit-action held-out set
    logit = w_a * logit(a) + w_b * logit(b_norm) + bias
    f.weak_label = sigmoid(logit)
    # Measurement-error term: reliability of channel A estimated on explicit set
    # r_a = P(a_raw = 1 | explicit accept) - P(a_raw = 1 | explicit reject)  (Youden's J)
    # Propagate as variance: var_a = r_a * (1 - r_a) / n_explicit_span
    f.label_confidence = agreement(a, b_norm) * r_a  # 1 - |a - b_norm| times reliability

# Phase 2b: reliability estimation on explicit-action held-out set
for span_type in {AST-addressable, non-AST}:
    explicit_subset = explicit_set[span_type]
    r_a[span_type] = youden_j(a_raw, explicit_label)  # sensitivity + specificity - 1
    # r_a in [0,1]; if r_a < 0.1, channel A is uninformative for this span type

# Phase 3: censoring-aware verifier training
verifier = Qwen3.5-35B-A3B-Base  # same base as LegoReview
for batch in silent_set ∪ explicit_set:
    for f in batch:
        if f.has_explicit_action:
            loss += CE(verifier(f), f.explicit_label)          # full weight
        else:
            loss += f.label_confidence * SoftCE(verifier(f), f.weak_label)  # weighted
    loss.backward()

# Phase 4: calibration head
# Fit temperature T on held-out explicit-action set; apply to silent predictions
# Report ECE on silent set with weak labels as reference
```

**(C) Why this design.** We chose a span-localized AST diff instrument over whole-PR diff signals because LegoReview's binary oracle already consumes whole-PR actions, so the only new information a diff can carry for the silent set is whether the *specific cited code region* changed, accepting the cost that findings citing non-AST-addressable regions (comments, naming) get noisier labels. We chose log-odds pooling with span-conditioned weights over a learned fusion network because the weights are fitted on the explicit-action held-out set where ground truth exists, accepting the cost that the fusion is linear in log-odds and cannot capture higher-order interactions between the two channels; a learned fusion head would be a variant of the two-module-plus-controller pattern (Anti-Pattern 4), which we deliberately avoid by making the fusion rule a fixed, fitted pooling rather than a learned router. We chose a censoring-aware weighted loss over imputation of silent labels as hard binaries because LegoReview's binary oracle is exactly the degenerate case where label_confidence is 1 for all findings — our loss reduces to LegoReview's loss on the explicit set and only differs on the silent set, accepting the cost that low-confidence silent labels contribute little gradient and the silent set's effective sample size is smaller than its nominal size. This is not a variant of LegoReview: LegoReview's oracle is a *function of reviewer actions only* and returns no label when actions are absent, whereas our instrument is a *function of code diffs* that produces a label precisely when actions are absent; a domain expert would not describe diff-based span-removal detection as a variant of discussion-action mining because the two signals are conditionally independent given the code span, which is the property that makes the combination informative rather than redundant.

**(D) Why it measures what we claim.** `a = 1.0` when the cited pattern is removed by a subsequent diff measures *finding correctness* because the assumption that a developer who silently fixes a flagged pattern thereby endorses the finding is what makes removal equivalent to acceptance; this assumption fails when a developer removes the pattern for an unrelated refactor reason, in which case `a` reflects coincidental code churn rather than endorsement. The churn-attribution control (excluding formatter/refactor/dependency/merge commits and requiring the edit to be the sole change to the cited span) operationalizes the assumption that the removal is causally attributable to the finding rather than coincidental churn; this control fails when an unrelated feature commit happens to remove the same AST pattern without referencing the finding, in which case `a` still reflects coincidental churn. `b_norm` from discussion sentiment measures *reviewer-community agreement with the finding* because the assumption that thread replies target the finding rather than the code author is what makes sentiment equivalent to agreement; this assumption fails when a thread drifts to style or process commentary, in which case `b_norm` reflects thread tone rather than finding validity. The span-conditioned log-odds pooling measures *graded confidence under conditional independence* because the assumption that revision-diff and discussion-sentiment channels are independent given the code span is what makes log-odds pooling the correct posterior combination; this assumption fails when a developer's decision to reply is itself caused by the same code change that triggers the diff, in which case the pooled logit double-counts one underlying cause and overstates confidence. The `label_confidence = (1 - |a - b_norm|) * r_a` sample weight measures *label reliability* because the assumption that channel disagreement indicates label noise rather than genuine ambiguity in the finding is what makes disagreement a reliability proxy, and `r_a` (Youden's J estimated on the explicit set) measures the diff channel's discriminative power; this assumption fails when a finding is genuinely borderline (both channels are partially right), in which case the weight under-trains exactly the ambiguous cases that motivate the work, and `r_a` fails to capture span-type-specific reliability when the explicit set is not representative of the silent set's span distribution.

## Contribution

(1) A graded weak-supervision instrument for silent review findings that combines span-localized AST revision diffs with discussion sentiment under a stated conditional-independence assumption, producing labels where LegoReview's binary oracle produces none. (2) A censoring-aware verifier training objective that provably reduces to LegoReview's objective on the explicit-action set and differs only on the silent residual, making the silent-set contribution directly comparable to the explicit-set baseline. (3) An analysis of which finding categories (correctness vs maintainability vs design) admit reliable diff-based instrumentation, since AST-addressable findings should calibrate better than prose-level ones.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Silent-finding subset of LegoReview PRs + explicit-action held-out set | Only source with both silent and explicit findings at scale |
| Primary metric | F1 on silent findings against held-out human adjudication (stratified sample of 400 silent findings, 95% CI reported) | Directly measures recovery of silent findings, not just binary actions |
| Baseline | LegoReview binary oracle (explicit-action only) | Tests whether diff channel adds signal beyond action mining |
| Baseline | Whole-PR diff heuristic (any post-finding commit) | Tests whether span localization matters versus coarse churn |
| Baseline | Discussion-sentiment-only classifier | Tests whether the revision channel is redundant with sentiment |
| Ablation-of-ours | CSF with uniform label_confidence (drop disagreement weighting and r_a) | Isolates the censoring-aware weighting contribution |
| Ablation-of-ours | CSF without churn-attribution control (include all commit types) | Tests whether confounding control improves silent-set F1 |
| Ablation-of-ours | CSF with learned fusion head (2-layer MLP, hidden=128, trained on explicit set) replacing log-odds pooling | Tests whether fixed pooling is sufficient |

### Why this setup validates the claim

The central claim is that silent findings carry recoverable signal through span-localized diff instrumentation that action-based oracles cannot see, and that combining this channel with discussion sentiment under conditional independence yields calibrated confidence. The LegoReview binary oracle is the critical baseline because it is the degenerate case of our method where silent findings receive no label at all; if our method beats it, the gain must come from the silent set, since on explicit findings our loss reduces to theirs. The whole-PR diff heuristic tests the localization sub-claim: if coarse churn matched span-localized AST intersection, the instrumentation would be unnecessary. The sentiment-only baseline tests the independence sub-claim: if sentiment alone matched the pooled model, the revision channel adds nothing. The uniform-weight ablation tests whether disagreement-based sample weighting actually improves calibration rather than merely shrinking effective sample size. The churn-attribution ablation tests whether excluding formatter/refactor/dependency/merge commits and requiring sole-span edits reduces false positives from coincidental churn. The learned-fusion ablation tests whether the fixed log-odds pooling is sufficient or whether a learned fusion head captures higher-order interactions. F1 against held-out human adjudication is the right metric because it penalizes both missed silent findings and spurious confident labels, which is exactly the trade-off the calibration head is meant to balance. The human adjudication sample is stratified by span-localized vs. not and sentiment-positive vs. not (400 findings, inter-annotator agreement reported as Cohen's κ), yielding a 95% confidence interval on F1 within ±0.05.

### Expected outcome and causal chain

**vs. LegoReview binary oracle** — On a case where a developer silently removes a flagged null-dereference pattern in a follow-up commit without commenting, the baseline produces no label because its oracle is a function of reviewer actions only, and absent actions it returns nothing, so the finding is dropped from training. Our method instead detects AST-node intersection between the cited span and the post-finding diff, assigns `a = 1.0`, and trains the verifier on this weak label with moderate confidence. We expect a noticeable F1 gain concentrated on the silent subset, with near-parity on the explicit subset where both methods see the same labels.

**vs. Whole-PR diff heuristic** — On a case where a PR touches hundreds of lines for an unrelated refactor after a finding about a specific loop bound, the baseline marks the finding as revised because any post-finding commit exists, producing a false positive label that teaches the verifier to endorse spurious findings. Our method instead checks whether the cited AST node set intersects changed nodes, so the unrelated refactor yields `a = 0.0` and the finding is correctly treated as unendorsed. We expect a gap on findings citing localized spans, with parity on findings whose cited regions are genuinely touched.

**vs. Discussion-sentiment-only classifier** — On a case where a thread drifts into style commentary after a correctness finding, the baseline reads positive thread tone as agreement and labels the finding valid, even though the code was never revised. Our method instead pools the sentiment log-odds with the revision-diff log-odds, so the absent revision signal pulls the pooled confidence down toward the prior. We expect the pooled model to show lower false-positive confidence on thread-drift cases while matching sentiment-only performance on threads that stay on-topic, producing a visible interaction effect rather than uniform improvement.

**vs. CSF without churn-attribution control** — On a case where a formatter commit touches the cited span without changing semantics, the uncontrolled variant assigns `a = 1.0` because the AST node set intersects, producing a false positive label. Our method excludes formatter commits via `classify_commit`, so `a = 0.0` and the finding is correctly treated as unendorsed. We expect the controlled variant to show higher precision on silent findings, with the gap concentrated on PRs containing formatter/refactor commits.

**vs. CSF with learned fusion head** — On a case where the two channels disagree strongly (e.g., positive sentiment but no revision), the learned fusion head may overfit to the explicit set's interaction patterns and produce overconfident labels on silent findings. Our fixed log-odds pooling remains calibrated by construction. We expect the learned fusion head to match or slightly exceed fixed pooling on explicit-set F1 but to show higher ECE on the silent set, confirming that fixed pooling is not merely a convenience.

### What would falsify this idea

If our gain over the LegoReview binary oracle is uniform across silent findings rather than concentrated on those with span-localized revisions, the diff channel is not the causal source of the improvement. If the uniform-weight ablation matches the disagreement-weighted model on silent-set calibration, the censoring-aware weighting contributes nothing and the central reliability claim is wrong. If the churn-attribution control does not improve precision on silent findings, the confounding control is ineffective and the endorsement assumption remains unverified.

## References

1. LegoReview: Scaling Code Review Data with Verification from Pull Request Histories
