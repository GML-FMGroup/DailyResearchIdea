# Re-grounding with Target-Identity Consistency for GUI Agents

## Motivation

Across the GUI-agent line, grounding is trained and evaluated as a static screenshot-to-coordinate mapping: UGround reports grounding accuracy on fixed screenshots, OS-ATLAS and SpiritSight optimize element grounding over static corpora, and Youtu-VL-GUI acts from screenshots without a post-action guarantee that the grounded target is still the intended one. After an action mutates the interface, the agent's next action inherits a stale target binding, so a visually plausible but identity-wrong element is clicked even though grounding accuracy on the original screenshot was high; the failure is structural because the grounding map is never re-evaluated against the agent's own action history.

## Key Insight

Because a GUI target's identity is a persistent label that survives visual re-rendering while its coordinates do not, re-grounding the same referring expression on the post-action screenshot and checking identity agreement turns the agent's action history into an executable invariant that detects coordinate drift before the next action is committed.

## Method

**What it is.** Target-Anchored Re-Grounding (TAR) is a closed-loop wrapper around any screenshot-only GUI agent: it takes the agent's referring expression for the intended target and the post-action screenshot, and returns either a committed action bound to a verified element identity or a re-grounding/abort decision, so that no action is issued on a target whose identity was not re-confirmed after the previous state change.

**Load-bearing assumption (stated explicitly).** TAR assumes that a frozen off-the-shelf visual encoder's cosine similarity between the pre-action crop and the post-action crop of the same referring expression is a calibrated, discriminative proxy for logical element identity — i.e., that the same logical GUI element re-rendered after a state change lands near its prior embedding, while a different element (even a visually similar one) lands far from it. This assumption is not asserted; it is calibrated on a held-out set of annotated before/after crop pairs drawn from the target applications, and the operating point is reported as a ROC curve rather than assumed. The assumption is known to be weakest exactly where the target setting is hardest: repeated list rows, icon-only toolbars, and near-identical controls, where appearance similarity is uninformative about identity.

**How it works.**

```python
def tar_step(agent, expr, prev_screenshot, prev_bbox, prev_identity, new_screenshot):
    # 1. Re-run visual grounding on the NEW screenshot with the SAME referring expression
    bbox_new, crop_new = grounder.locate(new_screenshot, expr)          # UGround-style visual grounder
    if bbox_new is None:
        return ABORT("target_absent_after_state_change", expr)

    # 2. Identity consistency check: compare the target's appearance/identity across state change
    identity_new = identity_encoder(crop_new)                          # frozen encoder, cosine space
    sim = cosine(identity_new, prev_identity)
    # TAU_ID is calibrated per application on a held-out pair set (see calibration below),
    # not a single global constant; reported as an ROC operating point.
    if sim < TAU_ID_LO:                                                # calibrated lower bound
        return REGROUND(expr, new_screenshot)                          # one retry, then ABORT
    if sim < TAU_ID_HI:                                                # gray zone: ambiguous identity
        return ABORT("identity_ambiguous", expr)                       # verified-or-abstain

    # 3. Coordinate-drift check: did the target move under the same identity?
    drift = iou(bbox_new, prev_bbox)
    if drift < TAU_IOU:                                                # TAU_IOU = 0.50, calibrated
        # target identity persists but moved: rebind action to NEW coordinates
        return COMMIT(agent.act(expr, bbox_new), identity=identity_new, bbox=bbox_new)

    # 4. Stable target: commit the agent's next action against the verified binding
    return COMMIT(agent.act(expr, bbox_new), identity=identity_new, bbox=bbox_new)
```

Each committed action stores `(expr, bbox_new, identity_new)` as the anchor for the next state change, so the check is applied after every mouse or keyboard action, not only at episode start. When `sim < TAU_ID_LO` the wrapper re-grounds once with the same expression; a second failure aborts rather than guessing. When `sim` falls in the gray zone `[TAU_ID_LO, TAU_ID_HI)` the wrapper abstains rather than committing, so the contribution is 'verified-or-abstain' rather than 'thresholded similarity'.

**Calibration of TAU_ID and TAU_IOU.** A held-out calibration set of annotated before/after screenshot pairs with ground-truth element IDs is drawn from the target applications (macOSWorld's 30 apps, 5 languages). For each pair we record the cosine similarity of the frozen encoder's crops and the IoU of the two bounding boxes, labelled same-identity vs. visually-similar-different-identity. We report the ROC curve and the distribution of similarities for both classes, and set `TAU_ID_LO`/`TAU_ID_HI` at the operating point that bounds the gray zone (e.g., the 5th percentile of same-identity similarities and the 95th percentile of different-identity similarities, whichever are tighter), rather than asserting 0.80. `TAU_IOU` is set analogously from the same pair set. A sensitivity sweep over both thresholds is reported.

**Why this design.** We chose to re-run the *same* referring expression on the post-action screenshot rather than letting the agent re-plan a fresh instruction, because re-planning changes the target specification and makes identity comparison ill-posed, accepting the cost that a genuinely mis-specified expression is caught as an abort rather than silently repaired. We chose a frozen off-the-shelf identity encoder with a calibrated cosine threshold over a learned consistency head, because a learned head would be trained on the same static screenshots that cause the drift and would inherit the bias, accepting the cost that the threshold is not adapted per application beyond the calibration set. We chose to rebind coordinates when identity persists but IoU drops below 0.50 rather than aborting on any movement, because legitimate layout shifts (scroll, window resize) are common and aborting would make the agent unusable, accepting the cost that a wrong element that happens to be visually similar can pass. This is not a variant of static grounding benchmarks such as UGround or OS-ATLAS: those score a single screenshot-to-coordinate mapping, whereas TAR makes the mapping conditional on the agent's own prior action and verifies it before commitment.

**Why it measures what we claim.** The identity cosine similarity `sim` measures target-identity consistency across a state change because it assumes the frozen encoder maps the same logical GUI element to nearby embeddings despite re-rendering; this assumption fails when two distinct elements are visually near-identical (e.g., repeated list rows or icon-only toolbars), in which case `sim` reflects visual similarity rather than element identity. The IoU drift `iou(bbox_new, prev_bbox)` measures coordinate drift under a persistent identity because it assumes the bounding box is a faithful proxy for where the same element now lives; this assumption fails under occlusion or partial rendering, in which case IoU reflects visibility rather than displacement. The abort/commit decision measures whether the agent's action is bound to the intended target because it assumes the referring expression uniquely identifies the target; this assumption fails when the expression is ambiguous, in which case the decision reflects expression quality rather than grounding reliability. The calibration experiment directly measures the first assumption's failure mode by reporting the false-positive rate of the identity check on a curated set of visually similar element pairs.

## Contribution

(1) Target-Anchored Re-Grounding (TAR), a closed-loop wrapper that re-grounds the same referring expression after every GUI state change and gates action commitment on an identity-consistency and coordinate-drift check coupled to the agent's action history. (2) A design principle that target identity, not coordinates, is the stable quantity across GUI state changes, yielding a verification signal that static grounding accuracy cannot provide. (3) A diagnostic protocol that separates stale-binding failures from grounding failures by replaying agent trajectories with and without re-grounding.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | macOSWorld multilingual interactive tasks (202 tasks, 30 apps, 5 languages) | Dynamic desktop state changes stress post-action re-grounding |
| Dataset | GUI-World video tasks (dynamic/sequential GUI understanding) | Second dynamic benchmark to test benchmark-specificity |
| Dataset | Web-based interactive benchmark (e.g., WebArena-style) | Third platform to test cross-platform generality |
| Primary metric | Task success rate | Captures whether committed actions hit intended targets |
| Secondary metric | Per-subset success rate (static vs. scroll/resize/re-render/repeated-similar) | Isolates where the identity check matters |
| Secondary metric | Identity-check false-positive rate on curated visually-similar pairs | Validates the load-bearing cosine proxy |
| Secondary metric | Latency overhead (extra grounding calls, encoder inference) | Establishes practical significance |
| Baseline | Youtu-VL-GUI | Strong GUI-only agent without post-action identity check |
| Baseline | UGround agent | Static visual grounding baseline, no state-change verification |
| Baseline | OS-Atlas agent | Cross-platform action model, no closed-loop target anchoring |
| Baseline | Re-ground and re-plan (fresh expression) | Isolates identity-anchor mechanism vs. re-planning |
| Baseline | Re-ground with fresh expression | Isolates same-expression anchoring vs. fresh-expression re-grounding |
| Ablation-of-ours | TAR without identity check | Isolates contribution of identity consistency versus coordinate drift |
| Ablation-of-ours | TAR with global TAU_ID=0.80 (uncalibrated) | Tests whether calibration matters |
| Ablation-of-ours | TAR with gray-zone default COMMIT | Tests verified-or-abstain vs. thresholded similarity |

### Why this setup validates the claim

The central claim is that no action should be committed until the intended target's identity is re-confirmed after the previous state change. macOSWorld is the right primary testbed because its interactive macOS tasks force layout shifts, window changes, and multilingual instructions where a static screenshot-to-coordinate mapping can silently bind to the wrong element. GUI-World and a web-based interactive benchmark test whether the effect is benchmark-specific rather than an artifact of macOSWorld's task distribution. Youtu-VL-GUI tests whether a strong GUI-only agent still fails when it lacks an explicit post-action identity check; UGround and OS-Atlas test whether static grounding quality alone is sufficient. The 're-ground and re-plan' and 're-ground with fresh expression' baselines isolate whether the identity-anchor mechanism itself is novel, rather than the mere act of re-grounding. The ablation removes the identity-consistency gate while keeping coordinate re-binding, so any gain that disappears without it is attributable to identity verification rather than mere re-grounding. The calibration experiment on annotated before/after pairs with ground-truth element IDs directly tests the load-bearing assumption that cosine similarity of frozen crops is a discriminative proxy for logical element identity, reporting the ROC and the false-positive rate on visually similar pairs. Task success rate is the right primary metric because TAR's predicted effect is fewer committed actions on wrong targets, which should surface as higher end-to-end task completion rather than better single-step grounding scores. Per-subset reporting tests the falsification criterion that gains concentrate on dynamic subsets. Latency overhead establishes practical significance.

### Expected outcome and causal chain

**vs. Youtu-VL-GUI** — On a case where a macOS task scrolls a list and the target row shifts position, the baseline produces an action at stale coordinates because it commits from the prior screenshot without re-confirming the target after the state change. Our method instead re-runs the same referring expression on the new screenshot, checks identity similarity, and rebinds the action to the verified new bounding box. We expect a noticeable gap on tasks involving scroll, resize, or multi-window transitions, with near parity on static single-screen tasks.

**vs. UGround agent** — On a case where two visually similar toolbar icons appear after a state change, the baseline produces a wrong-element click because static grounding scores a single screenshot-to-coordinate mapping and has no prior-action anchor to disambiguate identity. Our method instead compares the new crop against the stored identity anchor and triggers re-grounding or abort when similarity drops below the calibrated threshold. We expect fewer wrong-target commits on icon-dense and repeated-row subsets, with the largest gains where the baseline's grounding confidence is high but identity is ambiguous.

**vs. OS-Atlas agent** — On a case where a dialog re-renders and the intended button moves while a visually similar control occupies the old location, the baseline produces a click on the wrong control because its cross-platform action model does not condition on the agent's own prior action. Our method instead treats the prior binding as an anchor, detects the coordinate drift under persistent identity, and commits against the new verified location. We expect a moderate success-rate gain concentrated on dynamic desktop tasks, and little difference on clean single-step grounding cases.

**vs. Re-ground and re-plan (fresh expression)** — On a case where the agent re-plans a fresh instruction after the state change, the baseline may bind to a different target specification than the original, making identity comparison ill-posed and potentially repairing a mis-specified expression silently. Our method keeps the same referring expression so the identity anchor remains comparable, accepting that a genuinely mis-specified expression is caught as an abort. We expect TAR to match or exceed the re-plan baseline on dynamic subsets while producing fewer silent target substitutions; the comparison isolates whether the identity-anchor mechanism itself contributes beyond re-grounding.

**vs. Re-ground with fresh expression** — On a case where the fresh expression is more specific than the original, the baseline may ground correctly where TAR aborts. We expect the fresh-expression baseline to win on a small subset of ambiguous-expression cases and TAR to win on identity-consistency cases, with the net difference reported per subset.

### What would falsify this idea

If TAR's gain is uniform across static and dynamic subsets rather than concentrated on tasks with scroll, resize, re-render, or repeated visually similar elements, then the identity re-confirmation mechanism is not the cause of improvement. Likewise, if removing the identity check produces the same success rate as full TAR, or if the calibrated identity check's false-positive rate on visually similar pairs is not lower than the uncalibrated 0.80 threshold, the central claim that post-action identity verification is necessary would be false.

## References

1. Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use
