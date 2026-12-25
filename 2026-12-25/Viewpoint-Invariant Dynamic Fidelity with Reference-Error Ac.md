# Viewpoint-Invariant Dynamic Fidelity with Reference-Error Accounting for Camera Redirection

## Motivation

Existing camera-redirection evaluation leaves dynamic-scene fidelity unanchored across viewpoints: RetakeBench's object fidelity and camera accuracy are computed against a reconstructed pseudo-4D ground truth whose reconstruction and subject-completion errors are never separated from model failures, while distribution-level metrics such as FVD/JEDi and MLLM judges score rendered frames without any trajectory-consistent subject reference, so CLIP, FID/FVD, and VBench can reward videos that ignore the trajectory. The structural root cause is that fidelity is defined in a fixed target-view frame rather than in a canonical subject-centric state that is shared across all target trajectories, and the reference used to score fidelity is treated as error-free even though it is itself a lossy reconstruction.

## Key Insight

Scoring a redirected video by the discrepancy between its back-projected subject-centric 4D state and a canonicalized trajectory-consistent reference makes the fidelity signal invariant to the target viewpoint by construction, and propagating the reference's own reconstruction residual into the score as an explicit evaluator-error term turns an unmodeled confound into a reported uncertainty interval rather than a hidden bias.

## Method

**What it is.** We propose **CIVIC** (Canonical-View Invariant Fidelity with Calibrated reference error), an evaluation protocol that takes as input a source monocular dynamic video, a target camera trajectory, and a candidate redirected video, and outputs a viewpoint-invariant object-fidelity score, a camera-accuracy score, and an evaluator-error term with a calibrated confidence interval.

**Load-bearing assumption (stated explicitly).** CIVIC assumes that a subject-centric 4D state reconstructed from a single monocular source video — including its completed moving subject — is a sufficient, viewpoint-invariant statistic of the true moving subject, so that canonical re-renders of the candidate and of the reference can be compared meaningfully across arbitrary target trajectories. This assumption is only as good as the evidence supporting the canonical views: geometry that the source video never observed (extrapolated azimuths, disoccluded regions) is hallucinated by the reconstruction prior, and the ensemble envelope can be under-dispersed when the K backbones share that prior. CIVIC therefore restricts the scored canonical view set to evidence-supported views, reports extrapolated views as a separate unverifiable residual, and calibrates the envelope against a held-out set where true 4D state is known.

**How it works.**

```pseudocode
INPUT: source video V_s, target trajectory T, generated video V_g,
       reconstruction ensemble R = {R_1..R_K} (K=5; K=3 sensitivity variant),
       canonical view set C (M=8 azimuths, 45 deg spacing),
       calibration set Cal (held-out scenes with known 4D ground truth)

# Phase 1: build the observation-anchored canonical reference and its error envelope
for k in 1..K:
    S_k = reconstruct_4D(V_s; R_k)          # static geometry + moving-subject track
    S_k = complete_moving_subject(S_k)      # subject-centric 4D state
    for c in C:
        I_ref[k,c] = render(S_k, view=c)    # canonical re-render
        cov[k,c]   = visibility_coverage(S_k, view=c)   # fraction of pixels whose
                                                        # geometry is observed in V_s
I_ref[c]   = pixelwise_median_k(I_ref[k,c]) # consensus canonical reference
E_ref[c]   = pixelwise_MAD_k(I_ref[k,c])    # reference error envelope per canonical view
cov[c]     = median_k cov[k,c]
C_sup      = {c in C : cov[c] >= 0.5}       # evidence-supported canonical views
C_ext      = C \ C_sup                      # extrapolated views, reported separately

# Phase 1b: calibrate the envelope against known 4D ground truth
for each scene in Cal (N_cal = 50 synthetic scenes, known S_true and T_true):
    run Phase 1 to obtain E_ref[c] and cov[c]
    err_true[c] = mean_pixel |I_ref[c] - render(S_true, view=c)|
rho   = Spearman(E_ref[c], err_true[c]) over all (scene, c) pairs
kappa = median_{scene,c} ( err_true[c] / (E_ref[c] + eps) )   # dispersion ratio
E_ref_cal[c] = kappa * E_ref[c]             # inflated envelope
if rho < 0.3: flag E_eval as UNCALIBRATED LOWER BOUND (no CI reported)

# Phase 2: canonicalize the candidate into the same subject-centric frame
S_g = reconstruct_4D(V_g; R_1)              # same backbone as reference, single pass
S_g = complete_moving_subject(S_g)
for c in C_sup:
    I_gen[c] = render(S_g, view=c)

# Phase 3: viewpoint-invariant fidelity over evidence-supported views only
for c in C_sup:
    d[c] = DINOv2_patch_distance(I_gen[c], I_ref[c])   # semantic + structural distance
    w[c] = 1 / (1 + mean(E_ref_cal[c]))                # down-weight unreliable views
F_obj = sum_{c in C_sup} w[c]*d[c] / sum_{c in C_sup} w[c]
R_ext = mean_{c in C_ext} mean(E_ref[c])               # unverifiable residual, not scored

# Phase 4: camera accuracy in canonical object-centric coordinates
A_cam = mean_t || log( T_g(t)^{-1} T(t) ) ||_SE3   # pose error of candidate vs target

# Phase 5: evaluator-error term and calibrated interval
E_eval = mean_{c in C_sup} mean(E_ref_cal[c])      # calibrated reference residual
CI     = bootstrap_over_K_and_c(F_obj, E_eval, B=1000)

# Phase 6: joint report (never a single scalar)
RETURN (F_obj, A_cam, E_eval, CI, R_ext, per-view d[c], C_sup, C_ext)
```

**Why this design.** We chose to compare candidates in a *canonical, subject-centric view set* rather than in the target camera view because the target view is exactly the quantity that varies across trajectories; scoring there conflates viewpoint change with fidelity loss (the same failure RetakeBench's target-view object fidelity inherits). We chose a *reconstruction-ensemble median plus MAD envelope* over a single pseudo-4D reconstruction because a single reconstruction cannot distinguish model error from reconstruction error, accepting the cost of K=5 reconstructions per source video and the risk that correlated backbone errors shrink the envelope. We chose *inverse-envelope weighting over canonical views* rather than uniform averaging because views whose reference geometry is uncertain (e.g., heavily occluded or extrapolated regions) should not dominate the score, accepting that weighting can mask a genuinely bad view. We chose to *report an explicit E_eval term and bootstrap interval* rather than a single fidelity number because the evaluator is itself a lossy estimator; this is the structural departure from RetakeBench, which reports object fidelity as a point estimate against pseudo-4D ground truth, and from distribution metrics such as JEDi/FVD, which score rendered-frame distributions with no trajectory-consistent subject reference at all. A domain expert would not describe CIVIC as a variant of RetakeBench: the reference is canonicalized and error-enveloped rather than target-view, and the output is a joint (fidelity, camera accuracy, evaluator error) triple rather than two point scores.

**Why it measures what we claim.** `F_obj` (weighted canonical-view DINOv2 patch distance over evidence-supported views) measures *viewpoint-invariant dynamic object fidelity* because the assumption that a subject-centric 4D state is a sufficient statistic for the moving subject across target viewpoints makes canonical re-renders comparable regardless of target trajectory; this assumption fails when subject completion hallucinates geometry absent from the source video, in which case `F_obj` reflects the reconstruction prior rather than the candidate's preservation of the true subject. `w[c]` (inverse calibrated reference-envelope weight) measures *per-view reference reliability* because the assumption that ensemble MAD, inflated by the calibration ratio kappa, is monotone in reconstruction error makes low-MAD views trustworthy; this assumption fails when all K backbones share a systematic bias (correlated error), in which case `w[c]` reflects consensus bias rather than accuracy. `A_cam` (SE(3) log-pose error) measures *camera-trajectory following* because the assumption that recovered candidate poses are in the same object-centric frame as the target makes pose difference equal trajectory deviation; this assumption fails under pose-estimation drift on textureless or fast-moving scenes, in which case `A_cam` reflects pose-estimator failure rather than camera redirection error. `E_eval` (mean calibrated reference residual over supported views) measures *the evaluator's own error contribution* because the assumption that the calibrated ensemble envelope brackets true reconstruction error makes its mean an error proxy; this assumption fails when the ensemble is under-dispersed, in which case `E_eval` understates the true reference error and the reported interval is too narrow. `R_ext` (mean envelope over extrapolated views) measures *the unverifiable residual* because the assumption that extrapolated views carry no reliable evidence makes them unsuitable for scoring; this assumption fails when the source video actually observes those views, in which case `R_ext` overstates the unverifiable portion.

## Contribution

['CIVIC, a viewpoint-invariant dynamic-fidelity evaluation protocol that scores camera-redirected videos in a canonical subject-centric 4D frame with per-view reference-reliability weighting, and jointly reports an evaluator-error term with a bootstrap confidence interval.', 'A design principle: fidelity under viewpoint change must be defined against a trajectory-consistent canonical subject state rather than the target view, and any pseudo-4D reference must be accompanied by its own error envelope so that reconstruction artifacts are reported rather than absorbed into the fidelity score.', 'An analysis protocol that separates candidate model error from reference reconstruction error on real dynamic videos, enabling diagnosis of whether a low score is attributable to the generator or to the evaluator.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RetakeBench 83-case suite | Matches extreme-viewpoint redirection with trajectory ground truth |
| Dataset (extension) | 200 real dynamic videos, ≥3 candidate generators each | Tests generalization beyond 83 cases |
| Dataset (calibration) | 50 synthetic scenes with known 4D ground truth and trajectories | Calibrates E_ref against true reconstruction error |
| Primary metric | Spearman rank agreement with human trajectory-preservation judgments | Tests the claimed human alignment directly |
| Secondary metric | Per-subset rank agreement by viewpoint-change magnitude (small <30°, medium 30–60°, large >60°) | Substantiates the claimed scope of impact |
| Secondary metric | E_ref–true-error Spearman rho and bootstrap CI empirical coverage | Tests the calibration claim |
| Baseline | RetakeBench target-view object fidelity | Isolates the viewpoint-conflation claim |
| Baseline | VBench / CLIP / FID-FVD | Tests whether existing metrics miss trajectory failures |
| Baseline | JEDi | Tests distribution-metric insensitivity to per-instance failure |
| Ablation of ours | CIVIC without canonicalization | Isolates the canonical subject-centric reference mechanism |
| Ablation of ours | CIVIC without evidence-support mask (all M=8 views scored) | Isolates the observation-anchoring repair |
| Ablation of ours | CIVIC without envelope calibration (kappa=1) | Isolates the calibration repair |
| Ablation of ours | CIVIC with K=3 vs K=5 ensemble | Tests ensemble-size sensitivity |
| Invariance test | Apply known SE(3) transform to target trajectory; measure ΔF_obj and ΔA_cam | Empirically tests viewpoint invariance |

### Why this setup validates the claim
This design turns CIVIC's central claim into a comparative, falsifiable test. RetakeBench's target-view object fidelity is the closest competing reference-based evaluator, so any gain over it isolates the specific mechanism we claim matters: scoring in a canonical subject-centric view set rather than the varying target view. VBench, CLIP, and FID/FVD test the complementary sub-claim that distribution and semantic metrics reward videos that ignore the trajectory, and JEDi tests whether a stronger distribution metric still lacks per-instance trajectory-consistent subject reference. The ablation without canonicalization removes our mechanism while holding the reconstruction ensemble and DINOv2 distance fixed, so if our advantage survives only when canonicalization is present, the causal attribution is clean. The primary metric—rank agreement with human trajectory-preservation judgments—is chosen because the claim is about evaluator alignment on individual cases, where a rank correlation over the 83-case suite directly detects whether the predicted failure mode is being corrected; aggregate distribution scores would average it away. The 200-video extension and per-subset breakdown test whether the gain is concentrated where the mechanism predicts (large viewpoint changes) rather than uniform. The 50-scene synthetic calibration set and the SE(3) invariance test empirically ground the two load-bearing assumptions—that E_ref tracks true reconstruction error and that F_obj is invariant to target trajectory—rather than leaving them as stated caveats. The K=3 sensitivity ablation and the precomputed canonical renders keep the protocol feasible within the 3–6 month timeline.

### Expected outcome and causal chain

**vs. RetakeBench target-view object fidelity** — On a case where the target trajectory swings far from the source view, the baseline scores the candidate in that target view, so a correct redirection that looks geometrically unfamiliar is penalized while a video that ignores the trajectory and stays near the source view is rewarded; its mechanism conflates viewpoint change with fidelity loss. Our method instead compares canonical re-renders of the candidate and reference in the same subject-centric frame, so trajectory following is factored out of the fidelity term and measured separately by A_cam. We expect a noticeable rank-agreement gain concentrated on large-viewpoint-change cases (>60°), with near-parity on small-angle cases (<30°) where the target view is already canonical-like. The SE(3) invariance test should show ΔF_obj below a stated tolerance (e.g., <0.05 normalized distance) under a known trajectory transform while RetakeBench's target-view fidelity changes substantially.

**vs. VBench / CLIP / FID-FVD** — On a case where the generated video is visually plausible but drifts off the requested trajectory, these metrics produce high semantic and perceptual scores because they evaluate frame realism and text-video alignment without any trajectory-consistent subject reference; their mechanism gap is that camera following and subject preservation are invisible to them. Our method instead reconstructs the candidate into the same object-centric frame and measures pose error against the target trajectory plus canonical-view object distance, so the drift surfaces as both elevated A_cam and a fidelity drop. We expect these baselines to show weak or near-chance rank agreement with humans specifically on the trajectory-miss subset, while CIVIC separates that subset cleanly.

**vs. JEDi** — On a case where one candidate preserves the moving subject but misses the trajectory and another does the reverse, JEDi's distribution-level embedding distance yields similar values for both because it scores rendered-frame distributions with no trajectory-consistent subject reference and no per-instance decomposition. Our method instead reports F_obj and A_cam separately with an explicit E_eval term, so the two failure types land in different coordinates and the joint report distinguishes them. We expect JEDi to be nearly tied across the two candidates while CIVIC's joint triple separates them, producing higher rank agreement on the mixed-failure subset.

**vs. CIVIC ablations (no canonicalization, no evidence-support mask, no calibration, K=3)** — Removing canonicalization should collapse the large-viewpoint-change gain back toward RetakeBench's level. Removing the evidence-support mask should degrade rank agreement on cases where extrapolated views dominate, and should inflate E_ref's mismatch with true error on the synthetic calibration set. Removing calibration (kappa=1) should yield bootstrap CI coverage below nominal (e.g., <80% for a 95% CI) on the synthetic set, while calibrated CIVIC should approach nominal coverage. K=3 should produce E_ref within a stated tolerance (e.g., <10% relative difference) of K=5.

### What would falsify this idea
If CIVIC's rank-agreement gain over RetakeBench target-view fidelity is uniform across all viewpoint-change magnitudes rather than concentrated on the large-viewpoint-change subset where the predicted conflation occurs, or if the no-canonicalization ablation matches full CIVIC, then the canonical subject-centric reference mechanism is not what drives the improvement and the central claim is wrong. Additionally, if E_ref fails to correlate with true reconstruction error on the synthetic calibration set (rho < 0.3) or the calibrated CI coverage remains far below nominal, the evaluator-error accounting claim is unsupported.

## References

1. Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?
