# Observation-Identifiability Gated Voxel Completion for City Mesh Reconstruction from Sparse Aerial Views

## Motivation

Masked-voxel-completion city reconstruction (MetroMesh) learns a prior that fills unobserved occupancy behind tall buildings, but it provides no mechanism to distinguish occupancy that is uniquely determined by the sparse aerial observations from occupancy that is merely hallucinated by the prior — so completed geometry in occluded regions is presented with uniform confidence regardless of whether the input actually constrains it. This is a structural failure of the completion objective itself: masked-token reconstruction is trained to match the training distribution's completions, not to test whether the observed geometry uniquely determines the masked voxels, so identifiability of completed occupancy is never represented in the model's outputs. The same residual gap recurs across generative city reconstruction (e.g., GaussianCity's feed-forward unbounded synthesis and MetroMesh's chunked completion), where prior-dominated regions are indistinguishable from observationally determined ones.

## Key Insight

A voxel's occupancy is observationally identifiable exactly when the observed free-space and surface rays through the aerial views constrain it to a single value, and this constraint can be computed as a per-voxel ray-carving consistency score that is monotone in identifiability — a property the masked-completion prior cannot produce because it never conditions on whether the mask is recoverable.

## Method

**What it is.** We introduce IG-Mesh (Identifiability-Gated Mesh completion), which augments a MetroMesh-style masked-voxel-completion city reconstructor with a per-voxel observation-identifiability score computed by ray-carving the sparse aerial views, and uses that score to gate (flag/restrict) completion where the input does not uniquely determine unobserved occupancy. Inputs: sparse aerial images with poses and a fixed-metric chunk grid. Outputs: per-voxel occupancy, per-voxel identifiability score, per-voxel calibrated completion confidence, and a textured mesh with an explicit 'prior-dominated' flag mask.

**Load-bearing assumption (stated explicitly).** The method assumes that the per-voxel ray-carving identifiability score, computed only from observed free-space and surface rays, is a valid and monotone proxy for whether a masked voxel's occupancy is uniquely determined by the sparse aerial input — i.e., that low id_score (few or conflicting rays) reliably indicates non-identifiability rather than mere unobservedness, and that this geometric signal is conditionally independent of the learned completion prior's confidence so their conjunction isolates hallucination. This assumption is tested empirically in the experiment section (joint distribution of id_score and conf_cal, and a controlled synthetic stress test).

**How it works.**

```pseudocode
# Phase 1: Observation identifiability via ray carving (per chunk)
for each chunk C of fixed metric size S=64m:
    V = voxel grid over C at resolution r=0.25m
    for each pixel p in each aerial view v with pose T_v:
        ray R = backproject(p, T_v)
        for each voxel x along R up to first depth discontinuity:
            if R passes through x before any observed surface:
                free_count[x] += 1          # x is observed-empty
                view_dirs[x].add(v)         # record distinct view direction
            elif R terminates at observed surface inside x:
                surface_count[x] += 1       # x is observed-occupied
                view_dirs[x].add(v)
    # identifiability: a voxel is observationally determined iff all rays
    # that touch it agree, and at least one ray constrains it
    n_obs[x] = free_count[x] + surface_count[x]
    id_score[x] = |free_count[x] - surface_count[x]| / max(n_obs[x], 1)
    id_score[x] = 0 if n_obs[x] == 0       # unobserved: not identifiable
    # three-way decomposition (replaces binary n_obs==0 -> id_score=0)
    if n_obs[x] == 0:
        id_class[x] = 'unobserved'          # zero rays: excluded from hallucination claim
    elif id_score[x] >= tau_id and angular_spread(view_dirs[x]) >= theta_min=30deg:
        id_class[x] = 'observed_determined'
    else:
        id_class[x] = 'occluded_undecidable'  # few or conflicting rays, or low angular diversity

# Phase 2: Masked voxel completion conditioned on identifiability
for each chunk C:
    tokens = tokenize(V)
    masked = tokens where id_class[x] == 'occluded_undecidable' or id_class[x] == 'unobserved'
    occ_logits, conf_logits = MaskedVoxelCompletion(tokens, masked, geo_semantic_features(C))
    # geometry-anchored shortcut retained from MetroMesh
    occ_logits = geometry_anchor(occ_logits, observed_geometry(C))

# Phase 3: Calibrated completion confidence against observed geometry
# held-out observed voxels act as a calibration probe
for each held-out observed voxel set H (random 10% of observed voxels):
    conf_H = conf_logits[H]; correct_H = (argmax occ_logits[H] == occ_true[H])
fit isotonic calibrator g: conf_H -> P(correct)   # monotone, non-parametric
conf_cal[x] = g(conf_logits[x])
# self-supervised occlusion simulation to restore exchangeability:
# synthetically occlude observed regions (mask a random 10% of observed voxels
# that are behind a synthetic occluder) and treat ground truth as probe
for each synthetic occluded set O (10% of observed voxels behind synthetic occluder):
    conf_O = conf_logits[O]; correct_O = (argmax occ_logits[O] == occ_true[O])
fit isotonic calibrator g_occ: conf_O -> P(correct)
conf_cal_occ[x] = g_occ(conf_logits[x])   # used for occluded_undecidable class

# Phase 4: Identifiability gate
for each voxel x:
    if id_class[x] == 'observed_determined' and conf_cal[x] >= tau_conf=0.7:
        status[x] = 'observationally_determined'
    elif id_class[x] == 'occluded_undecidable' and conf_cal_occ[x] >= tau_conf:
        status[x] = 'unconstrained_flagged'   # completion allowed but flagged
    else:
        status[x] = 'low_confidence'            # completion restricted
mesh = texturize(occ_logits, status_mask)
assemble_chunks(mesh)   # overlapping chunk assembly as in MetroMesh
```

**Why this design.** We chose a ray-carving identifiability score over a learned uncertainty head because the masked-completion objective is trained to reconstruct the training distribution's completions, not to test recoverability, so a learned head would inherit the same prior-dominated bias it is meant to detect — accepting the cost that ray carving requires camera poses and is sensitive to pose noise. We chose isotonic calibration on held-out observed voxels over using raw logits because raw completion confidence is not calibrated for correctness under sparse views, accepting the cost that the calibrator must be refit per city and needs a held-out observed set. We chose to flag prior-dominated voxels rather than hard-restrict them because downstream mesh texturing can use the flag to shade or mark uncertain geometry, accepting the cost that the flag mask is an extra output the consumer must respect. A domain expert would not describe this as a variant of MetroMesh: MetroMesh's masked voxel completion treats all masked tokens as equally recoverable and never computes whether the mask is observationally identifiable, whereas IG-Mesh makes identifiability a computed, per-voxel quantity that gates the completion output.

**Why this measures what we claim.** `id_score[x]` measures observational identifiability of voxel x because the named assumption is that rays that pass through x before any observed surface are free-space evidence and rays terminating at a surface inside x are occupancy evidence, so agreement of all rays through x is equivalent to x being uniquely determined by the input; this assumption fails when tall buildings create occluded regions with zero rays (n_obs=0), in which case id_score is 0 and reflects unobservedness rather than non-identifiability — we therefore label such voxels 'unobserved' and exclude them from the hallucination claim. `conf_cal[x]` measures calibrated completion correctness because the named assumption is that held-out observed voxels are exchangeable with masked unobserved voxels under the same prior, so isotonic regression on held-out observed voxels yields a monotone map from raw confidence to correctness probability; this assumption fails when masked regions are systematically harder than held-out observed regions (behind tall buildings), in which case conf_cal overestimates correctness and the gate over-admits prior-dominated completions — we therefore use a separate calibrator g_occ fitted on synthetically occluded observed voxels for the occluded_undecidable class. The gate status `unconstrained_flagged` measures the motivation-level concept of separation between observationally determined occupancy and prior-dominated hallucination because the named assumption is that id_score and conf_cal are conditionally independent given voxel status, so the conjunction (low id_score AND high conf_cal) isolates prior-dominated hallucination; this assumption fails when the prior itself is confident in unobserved regions (as in MetroMesh's learned completion), in which case the flag reflects prior confidence rather than hallucination — we test this empirically by reporting the joint distribution and mutual information between id_score and conf_cal.

## Contribution

['A per-voxel observation-identifiability score computed by ray-carving sparse aerial views that separates observationally determined occupancy from prior-dominated completion, together with an identifiability gate that flags or restricts completion where the input does not uniquely determine unobserved occupancy.', 'An isotonic calibration procedure that maps masked-voxel-completion confidence to correctness probability using held-out observed voxels as a calibration probe, producing calibrated per-voxel completion confidence for city-scale mesh reconstruction.', 'A city mesh reconstruction pipeline (IG-Mesh) that outputs an explicit prior-dominated flag mask alongside occupancy and mesh, enabling downstream consumers to distinguish observationally determined from hallucinated geometry.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Three held-out cities (MetroMesh split) | Unseen cities test generalization of identifiability gating |
| Primary metric | Completion correctness on occluded-region voxels | Directly probes prior-dominated hallucination we claim to flag |
| Baseline | MetroMesh (masked voxel completion) | Tests sub-claim that uniform masking over-admits hallucinations |
| Baseline | Learned uncertainty head on MetroMesh | Tests sub-claim that learned heads inherit prior bias |
| Baseline | Raw-logit confidence gate (no calibration) | Tests sub-claim that isotonic calibration is necessary |
| Ablation-of-ours | IG-Mesh without identifiability gate | Tests sub-claim that ray-carving id_score is the active ingredient |
| Diagnostic | Joint distribution / mutual information of id_score and conf_cal | Tests conditional-independence assumption of the flag |
| Stress test | Controlled synthetic scene with known occupancy and artificially inflated prior confidence in occluded regions | Tests whether conjunction separates hallucination when independence is violated |

### Why this setup validates the claim

The central claim is that per-voxel observational identifiability, computed by ray carving and combined with calibrated completion confidence, separates genuinely determined occupancy from prior-dominated hallucination. The dataset choice matters because MetroMesh's own held-out cities contain exactly the tall-building occlusions that trigger the failure mode; evaluating there, not on training cities, prevents the prior from being credited for memorized geometry. MetroMesh tests the first sub-claim: if uniform masked-voxel completion treats unobserved and observed tokens alike, it should hallucinate confidently behind occluders, and our gate should flag those voxels. The learned-uncertainty-head baseline tests the second sub-claim: if a learned head inherits the completion prior's bias, it will assign high confidence to the same hallucinated regions, so calibration alone without ray-carving evidence cannot recover separation. The raw-logit gate isolates the contribution of isotonic calibration. The ablation removes the identifiability score while keeping calibration, so any gain attributable to id_score is visible. Completion correctness restricted to occluded-region voxels is the right metric because the predicted effect is localized there; a global metric would dilute the signal with easy observed-free-space voxels where all methods agree. The joint-distribution diagnostic directly tests the load-bearing conditional-independence assumption: if id_score and conf_cal are strongly correlated (high mutual information), the conjunction is confounded with occlusion and the 'unconstrained_flagged' label is not isolating hallucination. The controlled synthetic stress test provides a ground-truth check: by artificially inflating prior confidence in occluded regions, we can measure whether the gate still separates hallucination from determined occupancy when the independence assumption is violated.

### Expected outcome and causal chain

**vs. MetroMesh (masked voxel completion)** — On a case where a tall building occludes the region behind it, MetroMesh masks those voxels and completes them from the learned prior, producing confident but fabricated occupancy because its masked-completion objective never asks whether the mask is observationally recoverable. Our method instead computes id_score from ray carving, finds zero or conflicting rays behind the occluder, labels those voxels 'occluded_undecidable', and flags them as unconstrained rather than reporting them as determined. We expect a noticeable gap in flagged-vs-unflagged correctness separation on occluded subsets but near-parity on open-sky subsets where both methods are observationally constrained.

**vs. Learned uncertainty head on MetroMesh** — On a case where the prior is confidently wrong behind a building, a learned uncertainty head assigns low uncertainty to the fabricated voxels because it was trained on the same completion distribution and inherits its confidence bias. Our method instead grounds identifiability in geometric ray evidence independent of the learned prior, so the same voxels receive low id_score regardless of prior confidence. We expect the learned head to show high-confidence errors concentrated in occluded regions, while our gate concentrates its low-identifiability flags there, yielding a larger separation between flagged and unflagged error rates.

**vs. Raw-logit confidence gate** — On a case where completion logits are overconfident under sparse views, a raw-logit threshold admits many incorrect completions because logit magnitude does not track correctness probability. Our method instead fits isotonic calibration on held-out observed voxels (and a separate calibrator on synthetically occluded observed voxels for the occluded class), mapping raw confidence to empirical correctness. We expect the calibrated gate to reduce false admissions of incorrect completions on occluded subsets while preserving admissions on well-observed subsets, showing a gap versus the raw-logit gate that grows as view sparsity increases.

**vs. IG-Mesh without identifiability gate (ablation)** — On a case where calibration alone is applied but no ray-carving score exists, the gate cannot distinguish prior-dominated from observationally determined voxels because both can carry high calibrated confidence. Our method instead adds id_score as an independent evidence channel, so the conjunction isolates prior-dominated hallucination. We expect the ablation to match our method on observed subsets but to over-admit prior-dominated completions on occluded subsets, confirming that id_score, not calibration alone, drives the separation.

**Diagnostic (joint distribution / mutual information)** — We compute the mutual information between id_score and conf_cal on held-out cities. If it is high (e.g., >0.5 nats), the conditional-independence assumption is violated and the 'unconstrained_flagged' label is confounded with occlusion; we will then report the flag as a visibility-aware uncertainty map rather than a hallucination detector.

**Stress test (controlled synthetic scene)** — We construct a synthetic city with known ground-truth occupancy and artificially inflate the prior's confidence in occluded regions (by training on a biased dataset where occluded regions are always occupied). We measure whether the gate's flagged-vs-unflagged error separation persists. If it does not, the conjunction fails under violated independence, and we will report this as a limitation.

### What would falsify this idea

If the improvement over MetroMesh is uniform across occluded and open-sky subsets rather than concentrated on the occluded regions where ray-carving identifiability should differ, the central claim that identifiability gating isolates prior-dominated hallucination is wrong. Likewise, if the learned-uncertainty-head baseline matches our flagged-vs-unflagged error separation, then ray-carving evidence adds nothing beyond a learned confidence signal.

## References

1. MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion
