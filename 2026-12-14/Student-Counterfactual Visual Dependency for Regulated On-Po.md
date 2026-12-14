# Student-Counterfactual Visual Dependency for Regulated On-Policy Distillation

## Motivation

Existing compression-adaptation methods rely on a one-sided proxy for whether a response position depends on removed visual evidence: ResiSight counterfactualizes only the teacher (full-view vs. retained-view teacher predictions) and computes student perception on the retained-view rollout, so the student's own perception signal cannot separate genuine visual irrelevance from evidence that compression destroyed. The same scalar-proxy assumption recurs in Spotlight's token-perception estimate and EM-KD's affinity-based vision distillation, where a single disagreement or dependency score is treated as reliable even though it is measured under the compressed view the student actually sees. As a result, supervision can be applied to positions where the student has no access to the removed evidence, teaching hallucination rather than adaptation.

## Key Insight

At a fixed student prefix, the student's own probability margin between full-view and retained-view contexts is an identifiability signal: agreement means the retained view is sufficient for the student's next-token decision, while divergence localizes positions where the compressed-away evidence is still causally used by the student, so supervision can be gated on student-side causal necessity rather than teacher-side disagreement.

## Method

**What it is.** SCD-OPD (Student-Counterfactual Dependency for On-Policy Distillation) is a training-time gating rule for adapting a compressed vision-language decoder. For each on-policy student prefix it produces a per-position student visual-dependency score and a supervision weight that is applied to ResiSight-style full-view teacher distillation. Inputs: a student policy π_θ, a frozen full-view teacher π_T, the retained visual-token set R, the full visual-token set V, and a held-out probe set P of 512 on-policy prefixes drawn from the same instruction-tuning mixture as training (fixed seed, 512 prefixes × 1 rollout each, temperature 1.0). Outputs: a scalar weight w_t ∈ [0,1] per generated response position and the resulting distillation loss.

**Load-bearing assumption (stated explicitly).** The gate assumes that at a fixed on-policy student prefix, the student's own top-1 probability margin between the full-view and retained-view forward passes is a valid, monotone proxy for the student's causal reliance on the removed visual tokens, so that high m_t identifies exactly the positions where full-view teacher supervision is both needed and learnable. This assumption fails when the student's retained-view representation is itself corrupted by compression in a way that shifts both views similarly (e.g., a compressed token that is a poor summary of its source region), in which case m_t reflects shared compression error rather than removed-evidence reliance; it also fails when the retained view is confidently wrong (high margin, low accuracy) or when both views are wrong but disagree, in which case the gate up-weights full-view teacher targets at positions where the student's retained-view distribution is least trustworthy. The correctness-anchored sign rule and the random-pruned control below are the concrete calibration/verification story for this assumption.

**How it works.**

```pseudocode
# For each on-policy student rollout under retained view R
trajectory = sample_rollout(student=pi_theta, visual_tokens=R, temperature=1.0)
for prefix y_<t in trajectory:
    # Same student, same prefix, two visual contexts
    p_full = student_logits(pi_theta, visual_tokens=V, prefix=y_<t)
    p_ret  = student_logits(pi_theta, visual_tokens=R, prefix=y_<t)
    # Student-side counterfactual margin (identifiability signal)
    m_t = | p_full[argmax(p_full)] - p_ret[argmax(p_full)] |
    # Normalize by a fixed reference scale tau (calibrated on a 512-prefix held-out probe, tau = median m_t)
    d_t = clip(m_t / tau, 0, 1)
    # Teacher full-view target (frozen, full visual tokens)
    q_T = softmax(teacher_logits(pi_T, visual_tokens=V, prefix=y_<t) / T_distill)
    # Gate: only supervise positions where the student itself uses removed evidence
    w_t = d_t * (1 - Hellinger(q_T, p_ret))       # CBCG-style soft weight
    loss += w_t * KL(q_T || p_ret)
# PHR-style concentration: reweight positions by image-stabilization of the teacher
# (paired Hellinger between teacher full-view and teacher retained-view)
loss = sum_t w_t * KL(q_T || p_ret) / sum_t w_t
```

**Concrete calibration and verification of the load-bearing assumption (inside the existing pipeline).**

```pseudocode
# (1) Probe calibration of tau (run once per student architecture, before training)
P = 512 on-policy prefixes from the training instruction mixture, fixed seed
for prefix in P:
    m_probe = | p_full[argmax(p_full)] - p_ret[argmax(p_full)] |
tau = median(m_probe)          # fixed scalar; re-probed when student architecture changes

# (2) Correctness-anchored sign rule (replaces the raw absolute margin in the gate)
#     w_t is high only when the full-view student agrees with the teacher's full-view
#     argmax AND the retained-view student does not:
#     argmax(p_full) == argmax(q_T) != argmax(p_ret)
#     This removes the 'both views wrong but disagree' and 'retained view confidently wrong'
#     failure cases without changing the rest of the pipeline.

# (3) Shared-corruption control (third, randomly-pruned view)
R_rand = randomly_prune(V, keep_fraction = |R|/|V|, seed = fixed_per_example)
p_rand = student_logits(pi_theta, visual_tokens=R_rand, prefix=y_<t)
m_rand = | p_full[argmax(p_full)] - p_rand[argmax(p_full)] |
d_t = clip( (m_t - m_rand) / tau, 0, 1 )   # subtract view-sensitivity attributable to compression noise

# (4) Empirical validation of the identifiability claim (diagnostic, not a training loss)
#     For a sample of 256 positions, ablate the specific removed visual tokens that the
#     student's margin attributes to and measure the actual change in the student's top-1
#     probability; report the correlation between m_t and true token-ablation effect.
#     Also report the distribution of w_t (mean, median, fraction < 0.01) to show the
#     multiplicative gate does not collapse to near-zero on most positions.
```

**Why this design.** We chose to query the student itself under both views at the same prefix rather than reusing the teacher's disagreement as ResiSight does, because the teacher's reliance on removed evidence says nothing about whether the student's own retained-view decision is already stable; accepting the cost of a second student forward pass per prefix (roughly 2x student compute during training, no extra inference cost). We chose a probability margin on the top-1 token rather than a KL or entropy difference because the margin is directly the quantity that determines whether the student's argmax flips between views, which is the identifiability event we care about; accepting the cost that margin ignores mass shifts among non-top tokens. We chose a fixed, probe-calibrated scale τ rather than an adaptive per-batch normalization because per-batch normalization makes the gate non-stationary across token budgets and would let easy batches inflate difficulty; accepting the cost that τ must be re-probed when the student architecture changes. We chose to keep ResiSight's CBCG/PHR soft weighting on top of the student margin rather than replacing it, because the teacher full-view target is still the correct supervision signal and the gate should only decide where to apply it; accepting the cost that two gating signals (student margin and teacher Hellinger) must be combined multiplicatively, which can over-suppress positions where both are high. A domain expert would not describe this as a variant of ResiSight: ResiSight's CBCG computes disagreement between two teacher views, whereas SCD-OPD computes a student-side counterfactual that ResiSight's formulation structurally cannot produce, and the gate is on the student's own causal use of removed evidence, not on the teacher's.

**Why it measures what we claim.** The computational quantity m_t = |p_full[argmax(p_full)] − p_ret[argmax(p_full)]| measures student-side causal necessity of the removed visual evidence because the two forward passes share the identical prefix and differ only in the visual token set, so any change in the top-1 probability is attributable to removed visual tokens under the assumption that the student's computation is deterministic given prefix and visual context; this assumption fails when the student's retained-view representation has already been corrupted by compression in a way that shifts both views similarly (e.g., a compressed token that is itself a poor summary), in which case m_t reflects shared compression error rather than removed-evidence reliance. The normalized d_t = clip(m_t/τ,0,1) measures identifiability of the student's decision under the retained view because τ is calibrated on a held-out probe as the median margin, so d_t ≈ 0 corresponds to view-invariant (irrelevant) positions and d_t ≈ 1 to view-sensitive positions; this assumption fails when the probe distribution differs from the on-policy rollout distribution, in which case τ mis-scales the gate and d_t reflects probe-rollout mismatch rather than identifiability. The multiplicative weight w_t = d_t · (1 − Hellinger(q_T, p_ret)) measures the appropriateness of full-view supervision because it is high only when the student itself uses removed evidence (d_t high) and the teacher's full-view target is not already matched by the retained view (Hellinger low); this assumption fails when the teacher's full-view target is itself wrong on a position, in which case w_t up-weights a bad target and the metric reflects teacher error rather than student need. The PHR-style image-stabilization term measures whether a position's prediction is stabilized by the image, under the assumption that positions whose teacher predictions change between views are the ones where full-view supervision carries the most information; this fails when the teacher's two views disagree for reasons unrelated to the student's retained evidence. The correctness-anchored sign rule (argmax(p_full) == argmax(q_T) != argmax(p_ret)) measures whether the retained view is the cause of a student error that the full view can correct, because it requires the full-view student to agree with the teacher's full-view argmax while the retained-view student does not; this fails when the teacher's full-view argmax is itself wrong, in which case the rule gates on teacher error rather than student need. The random-pruned control m_rand measures view-sensitivity attributable to compression noise rather than to the specific removed tokens, because R_rand has the same keep fraction as R but is drawn independently of the student's margin; this fails when the random pruning happens to remove the same evidence-relevant tokens as R, in which case m_rand over-subtracts and d_t under-weights genuine removed-evidence reliance.

## Contribution

['SCD-OPD, a student-counterfactual visual-dependency estimator and gating rule that queries the student policy itself under full-view and retained-view contexts at the same prefix, producing a per-position identifiability signal that separates genuine visual irrelevance from compressed-away evidence.', "A design principle for compression-adaptation distillation: supervision should be gated on the student's own causal use of removed visual evidence rather than on teacher-side disagreement, with a probe-calibrated margin scale that makes the gate stationary across visual-token budgets.", 'A paired re-scoring pass protocol that adds one student forward pass per prefix during training while leaving inference cost unchanged, enabling reuse of existing full-view teachers without retraining them.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Qwen3.5-9B at 11.1% token retention | Matches ResiSight's reported operating point |
| Dataset (scaling) | Qwen3.5-9B at 5%, 11.1%, 25% retention | Tests whether advantage grows as retention shrinks |
| Dataset (family) | Second model family (e.g., LLaVA-1.5-7B) at 11.1% retention | Tests generality beyond one model family |
| Primary metric | Accuracy on evidence-dependent QA subset | Detects reliance on removed visual evidence |
| Secondary metric | Accuracy on evidence-independent QA subset | Checks near-parity where removed evidence is irrelevant |
| Secondary metric | Gate-selection precision/recall vs. human-annotated evidence-dependent positions | Directly tests the gate's identifiability claim |
| Secondary metric | Correlation between m_t and true token-ablation effect (256 sampled positions) | Validates the load-bearing assumption |
| Secondary metric | Distribution of w_t (mean, median, fraction < 0.01) | Shows the multiplicative gate does not collapse |
| Secondary metric | Wall-clock training overhead vs. ResiSight | Quantifies the 2x student compute cost |
| Baseline | ResiSight | Teacher-view gating baseline |
| Baseline | Compressed model | No adaptation baseline |
| Baseline | Supervised fine-tuning | Reference-response-only baseline |
| Ablation-of-ours | Teacher-disagreement gate replacing student margin | Isolates student-side counterfactual |
| Ablation-of-ours | Raw absolute margin (no correctness-anchored sign rule) | Isolates the sign-rule repair |
| Ablation-of-ours | No random-pruned control (m_rand = 0) | Isolates the shared-corruption control |
| Diagnostic | Deliberately corrupted retained tokens injected | Tests whether m_t degrades as predicted |

### Why this setup validates the claim

The central claim is that supervising positions where the student itself causally depends on removed visual evidence yields better adaptation than gating on teacher-view disagreement. ResiSight tests the teacher-side gate, the compressed model tests the no-adaptation floor, and supervised fine-tuning tests whether on-policy student dependence adds anything beyond reference-response learning. The ablation replaces our student-side margin with the teacher's disagreement, so any gain concentrated in the ablation gap is attributable to our specific mechanism rather than to generic on-policy distillation. The evidence-dependent QA subset is the right metric because our predicted effect is not uniform: it should appear precisely on questions whose answers require the discarded tokens. If the gain is uniform across easy and hard subsets, the mechanism claim is unsupported; if it concentrates where removed evidence matters, the causal chain is corroborated. The token-ablation correlation study directly tests the load-bearing assumption that m_t measures causal reliance on removed visual evidence rather than shared compression error: if m_t correlates with the actual top-1 probability change induced by ablating the attributed removed tokens, the identifiability claim is empirically supported; if not, the gate is measuring compression noise. The gate-selection precision/recall against human-annotated evidence-dependent positions tests the structural capability ResiSight cannot express, and the three-budget, two-family sweep tests whether the advantage is a general principle rather than a point fix. The w_t distribution check guards against the multiplicative gate collapsing to near-zero on most positions, which would make the ablation gap uninterpretable.

### Expected outcome and causal chain

**vs. ResiSight** — On a case where the teacher's two views disagree because the teacher relies on removed evidence but the student's retained-view decision is already stable, ResiSight up-weights full-view supervision at a position the student does not need, because its CBCG gate measures teacher disagreement rather than student dependence. Our method computes the student's own counterfactual margin under full versus retained tokens, so that position receives low weight and supervision concentrates on positions where the student's argmax actually shifts. We expect a noticeable gap on evidence-dependent questions but near-parity on questions answerable from retained tokens. We also expect SCD-OPD's gate-selection precision/recall to exceed CBCG's on a diagnostic set where teacher-view disagreement and student-view dependence are anti-correlated, and the gap to grow as retention shrinks from 25% to 5%.

**vs. Compressed model** — On a case where the retained tokens omit a small visual detail needed to answer a question, the compressed model produces a confident but wrong answer because it has no mechanism to recover discarded evidence. Our method identifies the positions where the student's full-view and retained-view predictions diverge and applies full-view teacher distillation exactly there, so the decoder learns to compensate for the missing detail. We expect a moderate accuracy gain on evidence-dependent questions, with the largest gains on questions whose answers require the pruned region, and minimal change on questions answerable from retained tokens.

**vs. Supervised fine-tuning** — On a case where the compressed student makes an error in its own generation that never appears in reference responses, supervised fine-tuning provides no corrective signal because it learns only from reference responses. Our method rolls out the student on-policy, detects the prefix where the student's retained-view prediction diverges from its full-view prediction, and applies teacher supervision at that exact position. We expect a clear improvement on on-policy error positions, visible as higher accuracy on questions where the student's initial rollout is wrong, while matching supervised fine-tuning on questions the student already answers correctly.

**vs. Teacher-disagreement gate ablation** — On a case where the teacher's two views disagree for reasons unrelated to the student's retained evidence, the teacher-disagreement gate up-weights supervision at a position where the student is already stable, because it cannot observe the student's own dependence. Our student-side margin assigns low weight there and concentrates supervision on positions where the student's argmax flips between views. We expect the ablation to recover only part of our gain, with the residual gap concentrated on positions where teacher disagreement and student dependence diverge, confirming that the student-side counterfactual is the active ingredient.

**vs. Raw-margin ablation (no correctness-anchored sign rule)** — On a case where the retained view is confidently wrong (high margin, low accuracy) or both views are wrong but disagree, the raw absolute margin up-weights full-view teacher targets at positions where the student's retained-view distribution is least trustworthy. Our correctness-anchored sign rule (argmax(p_full) == argmax(q_T) != argmax(p_ret)) gates those positions out. We expect the raw-margin ablation to show a smaller gain than the full method, with the gap concentrated on positions where the retained view is confidently wrong.

**vs. No-random-pruned-control ablation (m_rand = 0)** — On a case where compression has corrupted the retained representation so that both views shift similarly, the raw margin m_t reflects shared compression error rather than removed-evidence reliance. Subtracting m_rand (from a third, randomly-pruned view with the same keep fraction) isolates the specific removed-token effect. We expect the no-control ablation to over-weight positions with high shared compression error, and the full method to show a larger gain on the evidence-dependent subset; we also expect m_t to degrade as predicted when deliberately corrupted retained tokens are injected.

### What would falsify this idea

If our gain over ResiSight is uniform across evidence-dependent and evidence-independent subsets rather than concentrated where removed visual evidence is required, the claim that the gate targets student-side causal dependence is wrong. If the teacher-disagreement ablation matches our method on the evidence-dependent subset, the student-side counterfactual margin adds nothing beyond the existing teacher gate. If m_t does not correlate with the true token-ablation effect, or if the w_t distribution collapses to near-zero on most positions, the load-bearing identifiability assumption is unsupported.

## References

1. ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation
2. Spotlight on Token Perception for Multimodal Reinforcement Learning
3. Efficient Multi-modal Large Language Models via Progressive Consistency Distillation
