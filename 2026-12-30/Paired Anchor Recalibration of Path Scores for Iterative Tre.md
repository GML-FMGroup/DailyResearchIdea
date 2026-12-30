# Paired Anchor Recalibration of Path Scores for Iterative Tree-Search Code Repair

## Motivation

Iterative tree-search code repair methods such as SWE-Xplorer rely on scalar path scores to guide exploration, merge information from paths sharing a code state, and run a final tournament that selects the best patch, but those scores are produced at different search stages and on different code states, so the comparison assumes a cross-stage, cross-state comparability that the search procedure never establishes. AuPair shows that selecting the highest-scoring repaired candidate is the decision point in LLM code repair, yet it likewise treats candidates generated under different in-context examples as directly comparable. The structural failure is that merging paths and advancing iterations change the reference distribution against which a score is meaningful, so an uncalibrated scalar can rank a worse patch above a better one even when each score was accurate for its own state.

## Key Insight

A score is only meaningful relative to the distribution of scores on the code state it was computed on, so recalibrating every path score against paired anchor repairs drawn from the same state and the same search stage makes scores comparable across merges and tournament rounds without assuming they were comparable before.

## Method

## PARC: Paired Anchor Recalibration for Tree-Search Code Repair

**(A) What it is.** PARC is a score-calibration layer wrapped around SWE-Xplorer's iterative tree search. Its inputs are the current search tree (paths with code states and raw backbone scores), a held-out anchor bank of repair-quality references, and a per-state anchor sampling budget; its outputs are recalibrated path scores used for within-iteration selection, for post-merge re-ranking, and for the final tournament, plus the selected patch.

**Load-bearing assumption (stated explicitly).** PARC assumes that the paired anchor contrast `delta[node] = median(s_plus[a] - s_minus[a])` computed on held-out anchor states is a state-specific, transferable estimate of the score distortion affecting the node's own code state, so that subtracting `beta*(delta - mu_anchor)` places nodes from different failing-test sets and different search stages onto a common quality scale. This assumption is load-bearing and is not established by the search procedure; the calibration below is therefore made in-state wherever possible, and the held-out anchor bank is used only to fit the mapping from contrast to `q` on states where labels exist.

**(B) How it works.**

```pseudocode
# Anchor bank: held-out (buggy_state, reference_patch) pairs with scalar
# repair-quality labels q in [0,1] from a held-out suite (tests, static checks).
# Each anchor carries a state signature sig(state) = (failing-test set,
# touched-file set, repo commit).
# Anchor bank size: 100-200 anchors (curated), cached backbone scores for
# anchor repairs so repeated nodes do not re-pay the anchor cost.

function PARC_select(tree, anchors, K=4, N_anchor=6, beta=0.5, tau=0.0):
  # Fit the contrast-to-q map once, on the anchor bank, before search.
  # Regress q on the paired contrast over the anchor bank; fit a monotone
  # (isotonic) map f: contrast -> q_hat in [0,1]. This puts delta and
  # mu_anchor on a common scale instead of subtracting a score difference
  # from a [0,1] label mean.
  f = fit_monotone_map(anchors)   # isotonic regression, 100-200 anchors

  for iteration t in 1..T:
    # 1. Explore candidate paths from current frontier (backbone unchanged)
    frontier = expand(tree.frontier, backbone)

    # 2. Raw scores from the backbone scorer, per path
    for p in frontier:
      s_raw[p] = backbone_score(p)

    # 3. State-based information merge (inherited from SWE-Xplorer)
    for group G in group_by_code_state(frontier):
      merged[G] = combine_paths(G)            # SWE-Xplorer merge
      s_raw[merged[G]] = backbone_score(merged[G])

    # 4. Paired anchor calibration, applied to every path AND every merge
    for node in frontier + merged_nodes:
      # 4a. In-state paired contrast: score the node's own patch and a
      #     perturbed version of that same patch (same code state, same
      #     failing-test set). This is the primary, label-free offset.
      s_plus_node  = backbone_score(node.patch)
      s_minus_node = backbone_score(perturb(node.patch))
      delta_in[node] = s_plus_node - s_minus_node

      # 4b. Held-out anchor contrast, used only where the anchor signature
      #     actually matches the node's failing-test set; otherwise the
      #     anchor bank contributes only through the fitted map f.
      A = sample_anchors(anchors, sig(node.code_state), N_anchor)
      matched = [a for a in A if a.failing_tests == node.failing_tests]
      if matched:
        for a in matched:
          s_plus[a]  = backbone_score(repaired_from(a, node))
          s_minus[a] = backbone_score(repaired_from(a, perturbed(node)))
        delta_anchor[node] = median(s_plus[a] - s_minus[a] for a in matched)
      else:
        delta_anchor[node] = delta_in[node]   # fall back to in-state contrast

      # 4c. Common-scale offset: map the contrast through f to q-units,
      #     then subtract the anchor-relative offset.
      mu_anchor = mean(q[a] for a in matched) if matched else mean(q[a] for a in A)
      delta_q = f(delta_anchor[node])          # contrast -> q_hat in [0,1]
      s_cal[node] = s_raw[node] - beta * (delta_q - mu_anchor)

    # 5. Merge-invariance check: recompute calibration for merged nodes
    #    using the merged state signature, and record the rank shift.
    rank_shift[t] = kendall_tau(raw_ranks, cal_ranks)

    # 6. Select frontier for next iteration using calibrated scores
    tree.frontier = top_k(frontier + merged_nodes, key=s_cal, k=K)

  # 7. Final tournament over all retained patches, calibrated scores only
  finalists = collect_all_patches(tree)
  for p in finalists:
    s_final[p] = recalibrate(p, anchors, N_anchor, beta, f)
  winner = argmax(s_final)
  return winner, rank_shift, s_final
```

Hyperparameters used inline: anchor sample size `N_anchor=6` per node; anchor contrast weight `beta=0.5`; frontier width `K=4`; merge-invariance diagnostic `rank_shift` recorded each iteration; anchor bank size 100-200 curated anchors; monotone map `f` fitted by isotonic regression on the anchor bank; in-state contrast computed with one perturbed repair per node (halving the paired-contrast compute relative to two anchor repairs per node).

**(C) Why this design.** We chose a **paired anchor contrast** (`s_plus - s_minus` on the same anchor state) over fitting a global calibration map on held-out patches because the score distortion is state-specific: two nodes with different failing-test sets are scored against different reference distributions, and a global isotonic or Platt map would average those distortions away, accepting the cost that each node requires `2 * N_anchor` extra backbone calls. We chose to **recalibrate merged nodes from their merged state signature** rather than inheriting the pre-merge scores of the constituent paths because the merge operation changes the code state and therefore changes what a score means, accepting the cost of re-scoring after every merge. We chose a **median over anchors** rather than a mean because anchor repair outcomes are heavy-tailed when a held-out reference patch introduces new failures, accepting the cost of a slightly higher variance estimator. We chose to **apply the same recalibrated scores inside the search loop and in the final tournament** rather than calibrating only at the tournament, because a tournament-only fix leaves the exploration frontier ranked by uncalibrated scores and cannot repair earlier selection errors; this is where PARC differs from the SWE-Xplorer tournament design, which treats backbone scores from different iterations as directly comparable, and from AuPair-style best-of-N selection, which treats candidates from different in-context examples as directly comparable without any state-relative reference. We chose to **fit a monotone map `f` from contrast to `q` on the anchor bank** rather than subtracting a raw score difference from a `[0,1]` label mean, because the two quantities have no shared units and the sign of the correction would otherwise be unconstrained; the map is fitted once on 100-200 anchors and cached, so it adds no per-node backbone calls.

**(D) Why it measures what we claim.** The quantity `delta[node] = median(s_plus - s_minus)` measures **state-relative score distortion** because the paired contrast holds the anchor state fixed and varies only the repair attempt, so any difference in backbone score is attributable to the repair attempt rather than to the state; this assumption fails when the perturbed repair is not a valid repair of the same bug class, in which case `delta` reflects perturbation artifact rather than score distortion. The quantity `s_cal[node] = s_raw - beta*(delta_q - mu_anchor)` measures **cross-state comparable repair quality** because subtracting the anchor-relative offset places every node on a common reference scale defined by held-out `q` labels; this assumption fails when the held-out anchor bank does not cover the failing-test patterns of the node's state, in which case `mu_anchor` reflects a mismatched reference distribution rather than the node's true quality scale. The quantity `rank_shift = kendall_tau(raw_ranks, cal_ranks)` measures **ranking preservation under merging** because it compares the ordering of the same node set before and after recalibration; this assumption fails when the node set is small enough that ties dominate, in which case `rank_shift` reflects tie-breaking noise rather than genuine rank instability. The quantity `delta_in[node] = s_plus_node - s_minus_node` measures **in-state score distortion** because both scores are computed on the node's own code state and failing-test set, so no cross-state transfer is required; this assumption fails when the perturbed patch introduces new failures rather than a same-bug-class perturbation, in which case `delta_in` reflects perturbation artifact rather than distortion. The quantity `delta_q = f(delta_anchor[node])` measures **contrast in `q`-units** because `f` is a monotone map fitted on the anchor bank where both contrast and `q` are observed; this assumption fails when the anchor bank's contrast distribution does not overlap the node's contrast range, in which case `f` extrapolates rather than maps.

## Contribution

['PARC, a paired anchor recalibration layer for iterative tree-search code repair that re-scores paths and merged states against a same-state held-out reference before within-iteration selection, post-merge re-ranking, and final tournament selection.', 'A design principle for score comparability in search-based repair: scores must be calibrated relative to the state distribution on which they were computed, and merge operations require re-calibration from the merged state signature rather than inheritance of pre-merge scores.', 'An anchor bank construction protocol and a rank-shift diagnostic that quantifies how much merging and iteration change path rankings, enabling detection of uncalibrated tournament selection.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SWE-bench Verified | Real repo repair states with reproducible test feedback |
| Dataset | SWE-bench Multilingual | Cross-language check that calibration is not Python-specific |
| Primary metric | Resolved rate | Directly measures correct patch selection |
| Secondary metric | API cost and average runtime | Reports calibration overhead against SWE-Xplorer |
| Baseline | SWE-Xplorer | Same tree search, uncalibrated raw scores |
| Baseline | SWE-Search | Prior tree search with weaker path selection |
| Baseline | mini-SWE-agent | Single-trajectory backbone without search |
| Ablation-of-ours | PARC without anchor calibration | Isolates calibration from tree-search gains |
| Ablation-of-ours | PARC with anchor bank size 50 / 100 / 200 | Isolates anchor-bank composition effect |
| Ablation-of-ours | PARC with in-state contrast only (no anchor bank) | Tests whether transfer assumption is needed |
| Ablation-of-ours | PARC with raw `delta - mu_anchor` (no monotone map `f`) | Tests common-scale requirement |

### Why this setup validates the claim

SWE-bench Verified supplies genuine buggy states, failing-test sets, and held-out test labels, so the anchor bank and the state signature are meaningful rather than synthetic. SWE-bench Multilingual checks that the calibration benefit is not an artifact of a single language or repository distribution. Resolved rate is the right primary metric because PARC only changes which patch is selected; it never changes the backbone or the patch generator, so any gain must come from better ranking. API cost and average runtime are reported because the paired anchor contrast adds backbone calls, and the claim is only useful if the gain survives a realistic budget. SWE-Xplorer is the decisive baseline: it shares the identical search procedure and differs only in whether raw backbone scores are treated as comparable across states, so a gap there isolates the calibration claim. SWE-Search and mini-SWE-agent test whether the effect survives above weaker search and no search. The no-calibration ablation checks that the paired anchor contrast, not extra compute or tree structure, produces the gain; the anchor-bank-size ablation checks the composition sensitivity; the in-state-only ablation tests whether the transfer assumption is load-bearing; and the no-monotone-map ablation checks that putting `delta` and `mu_anchor` on a common scale is what makes the correction well-signed.

### Expected outcome and causal chain

**vs. SWE-Xplorer** — On a case where two frontier paths have different failing-test sets and one has a raw score inflated by an easy-to-satisfy local state, the baseline keeps the inflated path because its tournament treats backbone scores from different states as directly comparable. Our method instead subtracts a state-relative anchor offset computed from paired repairs on the same anchor state, so the inflated path is pushed down and the genuinely better patch survives. We expect a modest but consistent resolved-rate gain concentrated on instances whose candidate patches span heterogeneous failing-test sets, with near-parity where all candidates share one state, and we expect the gain to persist after subtracting the reported API-cost overhead.

**vs. SWE-Search** — On a case where early expansion is guided by scores that do not reflect cross-state repair quality, the baseline prunes promising branches before the tournament can recover them. Our method recalibrates inside the search loop, so the frontier is ranked on state-relative scores and the better branch is retained into later iterations. We expect a larger gap than against SWE-Xplorer, growing with iteration count, because calibration compounds across selection steps rather than acting once at the end.

**vs. mini-SWE-agent** — On a case where the single trajectory commits to a flawed patch early, the baseline has no mechanism to revisit or re-rank alternatives. Our method inherits tree search but adds calibrated ranking so the retained alternatives are ordered by comparable quality. We expect a clear resolved-rate advantage over the single-trajectory agent, though part of that gap is attributable to search itself; the no-calibration ablation is what separates the two contributions.

**vs. PARC ablations** — The in-state-only ablation is expected to match or slightly trail full PARC, which would show the anchor bank is contributing mainly through the fitted map `f` rather than through cross-state transfer; if it matches full PARC, the transfer assumption is not load-bearing. The no-monotone-map ablation is expected to underperform full PARC, showing that the common-scale map is what makes the correction well-signed. The anchor-bank-size ablation is expected to show a plateau between 100 and 200 anchors, with degradation at 50.

### What would falsify this idea

If PARC's gain over SWE-Xplorer is uniform across all instances rather than concentrated on cases with heterogeneous failing-test sets, or if the no-calibration ablation matches PARC, then the paired anchor contrast is not doing the claimed work and the central state-relative calibration claim is wrong. If the in-state-only ablation matches full PARC, then the cross-state transfer assumption is unnecessary and the anchor bank's role is limited to fitting the monotone map.

## References

1. SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search
