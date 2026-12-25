# Identity-Closed Evidence Chains for Person-Specific Understanding in Vision-Language Models

## Motivation

Human-Venus links annotations from diverse sources into person-specific evidence chains and treats those links as identity-sufficient, so an attribution after occlusion or an unobserved gap inherits the same status as one made from contiguous observations (E1, E7). The structural cause is that the chain is an aggregation record, not a state machine: it has no closure operator defining when a latent identity key may be carried across a gap, and no constraint requiring the key to be stable under viewpoint, layout, or annotation-source perturbation. The same gap recurs across the field: visual-conceptualization evaluations show models relying on form-specific pattern matching rather than representation-invariant reasoning (E3, E6), and fine-tuning for human-like visual cognition improves in-domain alignment without robust generalization to new visual characteristics (E2), so identity-continuity claims built on linked annotations remain untested under exactly the variations that should preserve a person's identity.

## Key Insight

Identity continuity is a closure property of an evidence chain rather than a similarity score between observations: a latent identity key may be committed across a gap only when the chain's evidence set is closed under the model's own representation-invariance relation, which makes post-gap attributions identifiable from the chain's structure instead of from raw appearance similarity.

## Method

## Identity-Closed Evidence Chains (ICEC)

**(A) What it is.** ICEC is a wrapper around a Human-Venus-style person-centric VLM that replaces unconditional annotation linking with a temporal-state machine over person tracks. Its inputs are per-frame person observations with source-tagged annotations, track segments, and gap intervals; its outputs are evidence chains in which every action- or intention-attribution edge carries a closure status and a calibrated identity confidence, and post-gap attributions are emitted only when the chain passes an invariance-closure check. **Load-bearing assumption (stated explicitly):** the closure test is a certificate about the *candidate* re-association, not about the committed chain alone — a latent identity key may be carried across a gap only if the pending observation, together with the committed chain, is invariant under the perturbation family P and the pending observation is consistent with the chain's last-seen state under P. Closure over the committed chain alone is treated as necessary but not sufficient; the pending observation and the gap-adjacent boundary evidence are always inside the tested evidence set.

**(B) How it works.**

```pseudocode
# Phase 1 — Track state machine (one instance per latent identity key k)
states = {ACTIVE, SUSPENDED, CLOSED}
# match_cost = 1 - cos(identity_encoder(o), identity_encoder(k.last_obs))
for each frame t, each detected person observation o with track id tau:
    if tau matches an ACTIVE key k and match_cost(o, k) < theta_match (0.35):
        k.state = ACTIVE; k.last_seen = t; append o to k.chain
    elif tau was ACTIVE and is now unmatched:
        k.state = SUSPENDED; k.gap_start = t
    elif k.state == SUSPENDED and match_cost(o, k) < theta_reid (0.55):
        # candidate re-association after a gap; NOT yet committed
        k.pending = o; k.pending_gap = t - k.gap_start

# Phase 2 — Invariance closure over the evidence set INCLUDING the candidate
# Perturbation family P = {viewpoint flip/crop, graph-layout re-render,
#   annotation-source swap, caption paraphrase} applied to each evidence item
# identity_encoder = frozen image/video encoder of the Human-Venus-style VLM
#   (CLIP-style ViT, 768-d embedding, L2-normalized); no fine-tuning of the encoder
for each key k with k.pending != None:
    E = k.chain + [k.pending]          # candidate is inside the tested set
    B = k.chain[-1]                    # gap-adjacent boundary evidence
    for p in P:
        z_orig = identity_encoder(E)
        z_pert = identity_encoder(apply(p, E))
        delta_p = 1 - cos(z_orig, z_pert)
    closure_gap = max_p delta_p
    # Swap-detection term: compare pending against the chain's last-seen state
    # under the same perturbation family, so a swap inside the gap is measurable
    swap_gap = max_p (1 - cos(identity_encoder(apply(p, k.pending)),
                              identity_encoder(apply(p, B))))
    # Closure: the key is invariant-closed iff every perturbation leaves the
    # identity embedding inside the same equivalence class as the committed chain
    # AND the pending observation is consistent with the last-seen state
    k.closed = (closure_gap < tau_inv (0.15)) and (swap_gap < tau_swap (0.20))

# Phase 3 — Commit or quarantine attribution edges
if k.closed and k.pending is not None:
    commit edge (k -> action/intention attribution of k.pending)
    k.chain.append(k.pending); k.state = ACTIVE
    k.identity_confidence = calibrate(k, heldout_probe_set)
else if k.pending is not None:
    quarantine edge as GAP_ATTRIBUTION_UNCLOSED
    k.identity_confidence = calibrate(k, heldout_probe_set)
    # attribution is reported with confidence, never silently linked

# Phase 4 — Confidence calibration
# Fit isotonic regression on a held-out set of (closure_gap, swap_gap, gap_length,
#   reid_score) -> empirical attribution correctness, per gap-length bin
# (bins: 0-5, 6-15, 16-30, 31-60, >60 frames; >=200 probe examples per bin)
confidence = isotonic_model(closure_gap, swap_gap, gap_length, reid_score)
```

The state machine never merges two keys; a candidate re-association creates a pending edge that is committed only after Phase 2. The invariance constraint is evaluated on the *committed chain plus the pending observation* (and on the gap-adjacent boundary evidence), not on the single candidate observation, so the closure status is a property of the evidence set rather than of a pairwise similarity, and a swap inside the gap produces a measurable closure violation rather than an unchanged chain response.

**(C) Why this design.** We chose an explicit three-state temporal machine over a learned end-to-end linker because the closure question ('may this key be carried across a gap?') is a discrete commitment that must be auditable and reversible, accepting the cost that hand-set match thresholds (0.35/0.55) require per-domain tuning. We chose a max-over-perturbations invariance gap over an average consistency loss because a single layout or annotation-source perturbation that breaks identity is sufficient to invalidate the closure claim, accepting the cost that max is sensitive to outlier perturbations and needs a curated perturbation family. We chose isotonic calibration on a held-out probe set over raw model log-probabilities because log-prob calibration for task correctness is unreliable, accepting the cost of maintaining a labeled probe set per deployment domain. We chose to include the pending observation and the gap-adjacent boundary evidence inside the closure test (with an explicit swap-detection term) because a closure test over the committed chain alone is structurally blind to an identity swap occurring inside the gap, accepting the cost of a second threshold (tau_swap = 0.20) and a slightly higher quarantine rate. This is not a variant of Human-Venus's annotation linking: Human-Venus aggregates linked annotations into evidence chains and treats the link as identity-sufficient (E1, E7), whereas ICEC makes the link conditional on a closure operator and quarantines unclosed attributions; a domain expert would not describe a conditional, perturbation-closed state machine as the same mechanism as unconditional annotation aggregation.

**(D) Why it measures what we claim.** `closure_gap` measures identity-continuity invariance because the named assumption is that the perturbation family P spans the visual-form, viewpoint, and annotation-source variations under which a person's identity should be preserved; this assumption fails when a perturbation changes identity-relevant content (e.g., a crop removes the only distinguishing garment), in which case `closure_gap` reflects content loss rather than identity instability. `swap_gap` measures whether the pending observation is consistent with the chain's last-seen state under P because the named assumption is that a genuine identity swap inside the gap will change the pending observation's perturbation response relative to the boundary evidence; this assumption fails when the swap is visually indistinguishable under P (e.g., identical clothing and build), in which case `swap_gap` reflects perturbation sensitivity rather than true continuity. `k.closed` measures whether an attribution edge is identity-supported because the assumption is that a chain closed under P *with the candidate inside the tested set* is sufficient to carry the latent key across the gap; this assumption fails when the gap contains a genuine identity swap that no perturbation of the committed chain or the pending observation can expose, in which case `k.closed` reflects within-chain invariance rather than true continuity. `identity_confidence` measures calibrated post-gap attribution reliability because the assumption is that the held-out probe distribution matches deployment gap lengths and re-identification difficulty; this assumption fails under distribution shift in gap length, in which case the confidence reflects probe-set calibration rather than deployment correctness. `quarantine` measures the method's refusal to commit identity-unsupported attributions because the assumption is that unclosed edges are exactly those at risk of identity error; this assumption fails when closure passes despite a swap, in which case quarantine reflects perturbation sensitivity rather than attribution risk.

**(E) Training and evaluation coupling.** The VLM is fine-tuned with a multitask objective that adds an identity-consistency term on perturbed evidence pairs and a closure-prediction auxiliary head; the closure head is trained on synthetic gaps with known continuity labels (including injected identity swaps), and the isotonic calibrator is fit only on held-out probe data, never on training chains. The wrapper-only configuration (frozen Human-Venus-style VLM, no auxiliary closure head, no fine-tuning) is run first; the fine-tuning stage is added only if wrapper-only results show a gap on long-gap subsets.

## Contribution

(1) Identity-Closed Evidence Chains (ICEC), a temporal-state-machine closure operator over person tracks that propagates a latent identity key across occlusion and unobserved gaps and commits action- or intention-attribution edges only when the committed chain is closed under a representation-invariance relation. (2) A design principle for person-centric VLMs: identity continuity is a closure property of the evidence set under viewpoint, layout, and annotation-source perturbations, not a pairwise similarity, so post-gap attributions should be reported with calibrated identity confidence and quarantine status rather than silently linked. (3) A closure-calibrated attribution protocol combining an invariance-gap statistic, gap-length conditioning, and held-out isotonic confidence calibration for post-gap person attributions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Human-Venus person-centric image/video evidence chains | Matches claimed person-level annotation-linking setting |
| Dataset (secondary) | One additional person-centric video re-identification / social-interaction benchmark | Tests whether closure status generalizes beyond Human-Venus |
| Primary metric | Post-gap attribution accuracy at matched coverage | Directly measures identity-supported attribution reliability |
| Secondary metric | False-closure rate on injected identity swaps | Operationalizes the sufficiency assumption behind closure |
| Secondary metric | Expected calibration error (ECE) per gap-length bin | Tests whether confidence is calibrated across gap lengths |
| Secondary metric | Quarantine rate vs. gap length | Shows how abstention scales with gap length |
| Baseline | Human-Venus unconditional annotation linking | Tests whether closure-conditioned linking improves over aggregation |
| Baseline | Pairwise re-ID threshold linking | Tests whether chain-level closure beats pairwise similarity |
| Baseline | Uncalibrated ICEC | Tests whether calibration and quarantine add reliability |
| Ablation-of-ours | ICEC without invariance closure | Isolates the closure operator's contribution |
| Ablation-of-ours | ICEC with closure over committed chain only (no pending/boundary evidence, no swap term) | Isolates the candidate-inclusive closure repair |

### Why this setup validates the claim
This design turns the central claim into a falsifiable comparison: if identity-closed evidence chains improve human understanding, then post-gap action and intention attributions should become more accurate specifically when identity continuity is uncertain. Human-Venus-style unconditional linking tests the sub-claim that closure-conditioned commitment beats aggregation that treats a link as identity-sufficient. Pairwise re-ID threshold linking tests the sub-claim that closure over the committed evidence chain beats a single pairwise score. Uncalibrated ICEC tests whether the reported confidence and quarantine behavior are meaningful rather than cosmetic. The ablation removing only the invariance-closure operator isolates the closure operator's contribution, and the ablation restricting closure to the committed chain (without the pending observation, boundary evidence, or swap term) isolates the candidate-inclusive repair that addresses the load-bearing assumption. The false-closure rate on injected identity swaps is the direct test of the sufficiency assumption: if closure passes as often on known swaps as on true continuations, the closure operator is not measuring identity continuity. Post-gap attribution accuracy at matched coverage is the right primary metric because it forces methods to commit to the same fraction of cases, preventing a method from appearing safer merely by refusing more attributions. Reporting ECE and quarantine rate per gap-length bin shows how reliability scales with the difficulty of the gap.

### Expected outcome and causal chain

**vs. Human-Venus unconditional annotation linking** — On a case where a person leaves frame, reappears after a gap, and a similar-looking bystander is nearby, the baseline produces a wrong post-gap action or intention attribution because it aggregates linked annotations without a discrete closure test. Our method instead holds the candidate as pending, evaluates invariance over the committed chain plus the pending observation and boundary evidence, and commits only when the chain is closed, otherwise quarantining the edge. We expect a noticeable accuracy gain on long-gap and crowded-reappearance subsets, with near-parity on short clean gaps where identity is unambiguous.

**vs. Pairwise re-ID threshold linking** — On a case where a single pairwise re-identification score is high but the committed chain is inconsistent under viewpoint or annotation-source perturbation, the baseline produces a confident but incorrect link because its decision depends on one similarity comparison. Our method instead computes a max-over-perturbations closure gap across the evidence set including the candidate and refuses commitment when any perturbation breaks identity. We expect fewer high-confidence identity errors on perturbation-sensitive subsets, with the largest gap where pairwise scores are high but chain invariance is low.

**vs. Uncalibrated ICEC** — On a case where gap length and re-identification difficulty shift between probe and deployment, the baseline produces poorly ordered confidence values because raw closure and re-ID scores are not mapped to empirical correctness. Our method instead fits isotonic calibration on held-out probe data and reports confidence with quarantine status. We expect better calibration error and more reliable abstention on shifted gap-length bins, while raw attribution accuracy may be similar.

**vs. ICEC with closure over committed chain only** — On a case where a genuine identity swap occurs inside the gap, the chain-only variant sees an unchanged committed chain and commits the swapped attribution, whereas the candidate-inclusive variant detects the swap through the pending/boundary swap term and quarantines the edge. We expect the candidate-inclusive variant to show a lower false-closure rate on injected-swap cases and a higher quarantine rate on those cases, with similar accuracy on true-continuation cases.

### What would falsify this idea
If ICEC's gain over unconditional linking and pairwise re-ID is uniform across all subsets rather than concentrated on long-gap, crowded-reappearance, and perturbation-sensitive cases, then the closure operator is not producing the predicted identity-continuity effect. If closure passes as often on known identity-swap cases as on true-continuity cases (false-closure rate not lower than the chain-only ablation), then the invariance check is not measuring the property it claims to measure.

## References

1. Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding
