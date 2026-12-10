# State-Conditioned Grounding Closure: Internalizing UI Actionability into GUI Grounding Outputs

## Motivation

Existing GUI grounding systems treat localization and actionability as separate problems: GUI-Actor's attention-based action head proposes candidate regions but has no representation of UI state, while ClickWise's Ground-then-Judge applies refusal and recovery as an external post-hoc filter over the grounding model's outputs. The structural root cause is that neither method defines a closure rule mapping UI-state predicates (blocked, disabled, missing) into the grounding output space, so a region that is visible but inadmissible remains a valid grounding output and must be rejected by a downstream judge that can disagree with the grounder. This gap recurs across the grounding literature: OS-ATLAS and UGround likewise produce coordinate outputs with no admissibility channel, so actionability is always handled outside the grounding function.

## Key Insight

If the admissibility predicate is computed from the same region embedding and the same forward pass that produces the grounding candidate, then the grounding output space is closed under UI-state predicates by construction, and the verifier's region score and the predicate's admissibility score become two coordinates of one jointly calibrated decision surface rather than two independent judgments that can disagree.

## Method

**What it is.** We introduce **SCGC** (State-Conditioned Grounding Closure), a GUI grounding module that augments GUI-Actor's attention-based action head with an actionability predicate head and a joint calibration layer. Its inputs are a screenshot, an instruction, and a UI-state encoding (dialog-overlay mask, disabled-flag features); its outputs are, for each candidate region, a tuple `(region, grounding_score, admissibility_score, joint_decision)` where `joint_decision ∈ {CLICK, REFUSE, RECOVER(action)}` and RECOVER carries the recovery action (e.g., close-dialog) annotated onto the region.

**How it works.**

```pseudocode
# Inputs: screenshot S, instruction I, UI-state encoding U = (overlay_mask M, disabled_feats D)
# Backbone: frozen VLM (Qwen2.5-VL-7B) + GUI-Actor action head A (trainable, ~100M)

1. V, P = VLM(S)                      # visual patch tokens P, hidden states V
2. R = A(V, I)                        # GUI-Actor action head: K candidate regions, K=5
                                      #   each r_k has embedding e_k and score g_k = sigmoid(logit_k)
3. for each candidate region r_k:
       p_k = PredHead([e_k ; Pool(M, r_k) ; Pool(D, r_k)])   # 2-layer MLP, hidden=512, GeLU
       #   Pool(M, r_k) = fraction of r_k covered by dialog-overlay mask
       #   Pool(D, r_k) = mean disabled-flag feature over r_k's patch tokens
       a_k = sigmoid(p_k)             # admissibility score in [0,1]
4. Joint calibration: temperature-scaled logits
       z_k = w_g * logit(g_k) / T_g + w_a * logit(a_k) / T_a + b
       #   T_g, T_a, w_g, w_a, b fit on held-out calibration split (500 pairs)
       #   by minimizing binary cross-entropy of CLICK-vs-not on ClickWise train split
       #   Assumption A: logit(g_k) and logit(a_k) are conditionally independent given e_k,
       #   so their sum is a calibrated joint logit. This assumption fails when shared e_k
       #   induces correlation, making the additive fusion miscalibrated.
5. Decision rule (closed form):
       if max_k z_k >= tau_click (=0.5):  output CLICK(argmax_k z_k)
       elif max_k a_k < tau_adm (=0.3) and recovery_head(r_k) returns action:
                                          output RECOVER(recovery_head(r_k)) annotated on r_k
       else:                              output REFUSE
6. recovery_head: 2-layer MLP (hidden=256, GeLU) over [e_k ; U] predicting one of {close_dialog, scroll_into_view, none}
```

**Why this design.** We chose to compute the admissibility score from the *same* region embedding `e_k` that the grounding head produces, rather than from a separate post-hoc judge over the rendered click, because a shared embedding makes the predicate a function of the grounding representation and thus enforces closure structurally; the cost is that the predicate cannot access information the grounding head discarded, so it inherits the grounder's visual blind spots. We chose a joint temperature-scaled calibration of `(g_k, a_k)` over a two-stage threshold cascade because a cascade reproduces exactly the grounding-judgment gap that ClickWise documents (models reject their own clicks when asked separately), whereas joint calibration forces the two scores onto a single monotone surface; the cost is that calibration requires held-out ClickWise-style pairs with admissibility labels, which limits transfer to new UI-state distributions. We chose a closed-form decision rule with fixed thresholds `tau_click`, `tau_adm` over a learned router because a learned router would reintroduce the two-module-plus-controller pattern (ANTI-PATTERN 4) and make the refusal behavior untrainable without additional RL; the cost is that the thresholds must be re-fit per platform. We chose to train only the action head and predicate head (~110M parameters) with the VLM frozen, following GUI-Actor's finding that a frozen backbone plus action head suffices, because full fine-tuning would compromise the VLM's general-purpose grounding and make the predicate's behavior entangled with backbone drift; the cost is that the predicate cannot correct systematic visual errors in the frozen backbone's patch features.

**Why it measures what we claim.** The quantity `a_k = sigmoid(PredHead([e_k; Pool(M,r_k); Pool(D,r_k)]))` measures *region admissibility* because the assumption is that the overlay-mask coverage fraction and disabled-flag pooling are sufficient statistics for the UI-state predicates Blocked and Disabled as defined in ClickWise; this assumption fails when a dialog is semi-transparent or a disabled control is rendered without a disabled attribute, in which case `a_k` reflects visual occlusion cues rather than semantic state. The quantity `z_k = w_g logit(g_k)/T_g + w_a logit(a_k)/T_a + b` measures *joint grounding-admissibility confidence* because the assumption is that the two logits are conditionally independent given the region and that temperature scaling makes each calibrated for its own binary task; this assumption fails when the grounding head and predicate head are correlated through shared `e_k` (which they are by design), in which case `z_k` reflects a coupled score whose calibration must be fit jointly rather than factorized—which is exactly why we fit `w_g, w_a, b` jointly on held-out pairs instead of composing separately calibrated scores. The output `RECOVER(action)` measures *recoverability* because the assumption is that the recovery head's action vocabulary {close_dialog, scroll_into_view, none} covers the recovery scenarios in ClickWise; this assumption fails for recovery actions requiring multi-step interaction, in which case RECOVER degenerates to REFUSE.

## Contribution

['SCGC, a grounding module that closes the grounding output space under UI-state predicates by computing a per-candidate-region admissibility score from the same region embedding and forward pass as the grounding score, with a closed-form joint decision rule producing CLICK, REFUSE, or RECOVER-annotated regions.', "A joint temperature-scaled calibration procedure over grounding and admissibility logits that replaces ClickWise's two-stage Ground-then-Judge with a single decision surface, eliminating the grounding-judgment gap by construction rather than by post-hoc reconciliation.", 'A design principle—state-conditioned closure—showing that admissibility must be a coordinate of the grounding output rather than an external filter, instantiated with a 110M-parameter trainable module on a frozen VLM backbone.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ClickWise (Missing/Blocked/Disabled splits) | Directly tests actionability refusal, our target behavior |
| Primary metric | Mean of click accuracy and refusal rate | Jointly penalizes missed clicks and wrong clicks |
| Baseline | GUI-Actor (coordinate-free grounding) | Tests whether grounding alone yields actionability |
| Baseline | Ground-then-Judge (training-free) | Tests whether post-hoc judgment suffices |
| Baseline | GUI-specialized direct grounding (15-model pool) | Tests the documented grounding-judgment gap |
| Ablation-of-ours | SCGC without joint calibration (cascade only) | Isolates joint calibration's contribution to closure |
| Ablation-of-ours | SCGC with learned joint head over [e_k; Pool(M,r_k); Pool(D,r_k)] | Tests whether additive fusion factorization is causal |

### Why this setup validates the claim

The central claim is that folding admissibility into the grounding representation—rather than judging clicks post-hoc—closes the grounding-judgment gap on Blocked and Disabled targets without sacrificing click accuracy on reachable ones. ClickWise is the right dataset because it is the only benchmark that separates Missing from Blocked/Disabled refusal, so a gain concentrated on Blocked/Disabled while Missing refusal stays flat is exactly the signature the mechanism predicts. GUI-Actor tests the sub-claim that grounding quality alone does not produce actionability: if a strong coordinate-free grounder still clicks blocked targets, the gap is representational, not localization. Ground-then-Judge tests the sub-claim that post-hoc judgment is insufficient: it recovers some refusal but cannot make the grounder's own representation admissibility-aware, so we expect it to trail a structurally closed module. The direct-grounding pool establishes the documented failure floor. The ablation—cascade without joint calibration—isolates whether the monotone joint surface, not merely adding a predicate head, drives the refusal gain. The additional ablation—learned joint head over [e_k; Pool(M,r_k); Pool(D,r_k)]—directly tests the conditional-independence assumption A: if the learned head matches the additive fusion, the factorization is not doing causal work; if it outperforms, the additive fusion is miscalibrated due to correlation. The combined metric is the correct detector because it forces the method to earn refusal without buying it through over-refusal, which a refusal-only metric would reward trivially.

### Expected outcome and causal chain

**vs. GUI-Actor** — On a case where a target button is visible but covered by a modal dialog, GUI-Actor produces a CLICK on the button because its action head scores only visual-semantic match and has no state channel. Our method instead lowers `a_k` via overlay-mask pooling on the same region embedding, pushing `z_k` below `tau_click` and emitting RECOVER(close_dialog). We expect a large refusal-rate gain on the Blocked subset with near-parity click accuracy on reachable targets, since the predicate only fires when mask coverage is high.

**vs. Ground-then-Judge** — On a case where a disabled control is rendered without a disabled attribute but with a greyed style, Ground-then-Judge accepts its own click because the judge sees the same rendered evidence the grounder saw and inherits the same blind spot. Our method instead pools disabled-flag features at training time so `a_k` is supervised against the semantic flag, not just pixels, and the joint calibration couples it to `g_k`. We expect a moderate refusal gain on Disabled, smaller than on Blocked, reflecting the residual reliance on visual cues.

**vs. GUI-specialized direct grounding** — On a case where the instruction names a target that is present but unreachable, the specialized baselines click almost always (≤2% refusal) because their training objective rewards localization only. Our method instead routes through the closed-form rule, refusing when `max_k a_k < tau_adm` and the recovery head returns none. We expect the largest gap on Blocked/Disabled refusal, with the Missing subset showing parity, confirming the gain is specific to state-conditioned admissibility rather than generic caution.

**vs. SCGC with learned joint head** — On a case where the additive fusion `z_k` is miscalibrated due to correlation between `g_k` and `a_k` through shared `e_k`, the learned joint head directly predicts the three-way label from `[e_k; Pool(M,r_k); Pool(D,r_k)]` and avoids the conditional-independence assumption. We expect the learned head to match or slightly outperform additive fusion on overall metric; if it significantly outperforms, the additive fusion's factorization is not doing causal work and the closure claim must be revised to rely on the learned head.

### What would falsify this idea

If our refusal gain is uniform across Missing, Blocked, and Disabled subsets—rather than concentrated on Blocked/Disabled with parity on Missing—the state-conditioning claim is wrong and the module is merely a global caution bias. Likewise, if the no-joint-calibration ablation matches the full method, joint calibration is not doing the causal work and the closure argument fails.

## References

1. ClickWise: From Target Presence to Actionability in GUI Grounding
