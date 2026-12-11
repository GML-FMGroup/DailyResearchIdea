# Occlusion-Aware Bimanual Feasibility Certification for Stance and Arm Selection in Mobile Manipulation

## Motivation

Existing mobile-manipulation agents such as MobileRUA select a stance and an arm by projecting a single-arm reachability mask onto the egocentric head view, which by construction cannot certify whether the non-selected arm is feasible at that stance; under self-occlusion the mask is silent about the hidden arm, so the agent's bimanual alternation rests on an unverified assumption rather than a two-arm feasibility statistic. This is a meta-level identifiability gap that recurs across the branch: any agent that grounds arm assignment in a head-view single-arm projection (MobileRUA's spatial prompts) inherits the same confound, because the projection is a partial observation of a two-arm feasibility event, not a certificate about it.

## Key Insight

The non-selected arm's feasibility is not a prediction problem but an occlusion-conditional identifiability problem: conditioning the certificate on the observed occlusion pattern (which arm is hidden by which surface) makes the two-arm feasibility statistic identifiable from egocentric RGB-D plus the TSDF map, whereas an unconditional single-arm mask is fundamentally unidentifiable in exactly the occluded stances where bimanual alternation matters.

## Method

**What it is.** We introduce OBC (Occlusion-aware Bimanual Certifier): a module that takes as input an egocentric RGB-D frame, the online TSDF map, a candidate stance pose, and a target object pose, and outputs for each arm a ∈ {L, R} a certified feasibility triple (f_a ∈ {feasible, infeasible, unidentifiable}, an occlusion-pattern label, and a feasibility margin), plus a joint statistic F = (f_L, f_R) that the stance/arm selector consumes in place of MobileRUA's single-arm head-view reachability mask.

**Load-bearing assumption (stated explicitly).** OBC's conditional certificate is trustworthy only under the assumption that TSDF free-space carving of an occluded arm's workspace shell yields a conservative over-approximation of the true free space. This assumption holds only for voxels the sensor has actually observed from some registered viewpoint; voxels never seen remain unobserved in standard TSDF fusion (KinectFusion, Newcombe et al. 2011; Voxblox, Oleynikova et al. 2017), so carving a shell that is by construction hidden behind an occluding surface produces mostly unknown space, not free space. To make this assumption explicit and checkable, OBC maintains a per-voxel observation count in the TSDF and computes, for each hidden shell, the observed-free fraction ρ_a = (number of shell voxels with observation count ≥ 1 and signed distance > 0) / (total shell voxels). The conditional certificate is emitted only when ρ_a ≥ tau_cov; otherwise f_a = unidentifiable regardless of the carved free-space count. This converts the identifiability claim from a passive-map claim into a coverage-conditioned claim, and the 'unidentifiable' escape hatch is applied to the certificate itself, not merely to the occlusion label.

**How it works.**

```pseudocode
INPUT: RGB-D frame I_t, TSDF map M_t (with per-voxel observation counts), candidate stance s, target pose g
HYPER: tau_infeas = 0.15 (margin threshold), tau_occ = 0.30 (occlusion fraction), tau_cov = 0.50 (minimum observed-free fraction for a conditional certificate), N_ray = 64

# Phase 1: per-arm occlusion-pattern labeling (the identifiability condition)
for a in {L, R}:
    R_a = set of N_ray rays from head camera toward arm-a workspace shell at stance s
    occ_a = fraction of R_a whose first hit in M_t is NOT the target object
    hidden_a = (occ_a > tau_occ)
    label_a = (hidden_a, which surface class dominates the occluding hits)

# Phase 2: per-arm feasibility certificate, conditioned on occlusion label AND map coverage
for a in {L, R}:
    if not hidden_a:
        # direct evidence: project arm-a reachability shell into I_t, count visible free-space voxels
        f_a, m_a = DIRECT_CERTIFY(I_t, M_t, s, g, a)   # feasible iff visible free voxels >= tau_infeas
    else:
        # occlusion-conditional: complete the hidden shell from TSDF free-space carving,
        # compute observed-free fraction rho_a, and certify only if coverage is sufficient
        shell_a, rho_a = TSDF_FREE_CARVE(M_t, s, a, label_a)   # returns shell voxels and observed-free fraction
        if rho_a < tau_cov:
            f_a, m_a = unidentifiable, 0.0   # certificate is about map coverage, not arm feasibility
        else:
            f_a, m_a = CONDITIONAL_CERTIFY(shell_a, g, a)
    emit (f_a, label_a, m_a, rho_a)

# Phase 3: joint two-arm statistic and stance/arm decision
F = COMBINE((f_L, m_L), (f_R, m_R))   # F is a 9-valued statistic, not a scalar score
if F has exactly one feasible arm: select it
elif F has both feasible: select the arm with larger margin m_a
elif F has neither feasible: reject stance s
else: reject stance s as unidentifiable (do NOT assume non-selected arm infeasible)
```

**Concrete definitions of the sub-routines.**

- `DIRECT_CERTIFY(I_t, M_t, s, g, a)`: project the arm-a reachability shell (a fixed set of 512 voxels sampled on the arm's kinematic workspace boundary at stance s) into the current RGB-D frame using the known camera pose; count voxels whose projected pixel is within the target object's segmentation mask and whose TSDF signed distance is > 0 (free). Let v_a be this count. Set m_a = v_a / 512. Emit f_a = feasible if m_a ≥ tau_infeas, else infeasible.

- `TSDF_FREE_CARVE(M_t, s, a, label_a)`: for each voxel in the arm-a shell, query M_t for signed distance and observation count. A voxel is observed-free if observation count ≥ 1 and signed distance > 0; observed-occupied if observation count ≥ 1 and signed distance ≤ 0; otherwise unobserved. Return the set of observed-free voxels and ρ_a = |observed-free| / |shell|.

- `CONDITIONAL_CERTIFY(shell_a, g, a)`: among the observed-free voxels in shell_a, count those within a 0.15 m radius of the target pose g (a grasp-relevant subset). Let w_a be this count. Set m_a = w_a / |shell_a|. Emit f_a = feasible if m_a ≥ tau_infeas, else infeasible.

- `COMBINE((f_L, m_L), (f_R, m_R))`: F is the ordered pair (f_L, f_R) with each f ∈ {feasible, infeasible, unidentifiable}, giving 9 possible values. The decision table is: (feasible, infeasible) → select L; (infeasible, feasible) → select R; (feasible, feasible) → select argmax_a m_a; (infeasible, infeasible) → reject stance; any pair containing at least one unidentifiable and no feasible arm → reject stance as unidentifiable; (feasible, unidentifiable) or (unidentifiable, feasible) → select the feasible arm but flag the stance as partially unidentifiable for logging.

**Why this design.** We chose to make the occlusion pattern an explicit conditioning variable rather than marginalizing it out, because marginalizing reproduces MobileRUA's single-arm mask and loses exactly the information that distinguishes 'the other arm is infeasible' from 'the other arm is hidden'; the cost is that the certifier must maintain a per-arm occlusion label and can return 'unidentifiable', which forces the stance selector to reject some stances it would previously have accepted. We chose TSDF free-space carving over a learned depth-completion network for the hidden shell, because the TSDF is already maintained by the SLAM stack and carving gives a deterministic, auditable feasibility region, accepting the cost that carving is conservative in cluttered shelves. We chose a 9-valued joint statistic F over a scalar bimanual score, because a scalar collapses the 'one feasible / both feasible / neither / unidentifiable' distinction that the arm-selection rule depends on, accepting the cost that the selector needs a small decision table rather than a threshold. A domain expert would not describe OBC as a variant of MobileRUA's reachability-mask prompt: MobileRUA projects one arm's mask and implicitly assumes the other arm infeasible, whereas OBC conditions on occlusion and map coverage to certify both arms and can return 'unidentifiable', which MobileRUA cannot represent.

**Why it measures what we claim.** The per-arm occlusion fraction occ_a measures whether arm a's feasibility is identifiable from the current view because the named assumption is that the TSDF's first-hit surface class is a sufficient statistic for what occludes arm a's workspace shell; this assumption fails when a thin transparent or highly reflective surface is not carved into the TSDF, in which case occ_a reflects map sparsity rather than occlusion and the certificate degrades to 'unidentifiable' rather than a false 'feasible'. The conditional certificate f_a measures the non-selected arm's infeasibility because the named assumption is that TSDF free-space carving of the hidden shell is a conservative over-approximation of the true free space; this assumption fails when the hidden shell's observed-free fraction ρ_a falls below tau_cov (e.g., because the shell is behind an unopened cabinet door and never observed), in which case f_a is set to 'unidentifiable' rather than reflecting stale map state, and the stance is rejected. The joint statistic F measures the bimanual feasibility event that grounds arm alternation because the named assumption is that the two arms' workspaces are conditionally independent given the stance and the TSDF; this assumption fails at torso-centered grasps where the two arms compete for the same free voxels, in which case F reflects per-arm feasibility without the competition term and the selector may pick the larger-margin arm that loses the competition.

## Contribution

["An occlusion-aware bimanual feasibility certifier (OBC) that replaces MobileRUA's single-arm head-view reachability projection with a per-arm certificate conditioned on an explicit occlusion-pattern label and backed by TSDF free-space carving, producing a 9-valued joint two-arm feasibility statistic rather than a single-arm mask.", 'A stance/arm selection rule that consumes the joint statistic and can reject a stance as unidentifiable, establishing the design principle that bimanual alternation should be grounded in a verified two-arm feasibility event rather than an assumption about the non-selected arm.', "An occlusion-pattern labeling procedure over egocentric rays into the TSDF that makes the identifiability condition of the certificate explicit and auditable, including the 'unidentifiable' outcome that prior single-arm mask pipelines cannot represent."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | BEHAVIOR-1K household tasks (100-task subset) | Cross-room search plus bimanual manipulation stresses occlusion. |
| Primary metric | Success rate split by occlusion-pattern subset (hidden-arm vs. fully-visible, defined by ground-truth occlusion fraction from simulator privileged state) | Isolates the predicted occlusion-conditional gain. |
| Secondary metric | Wrong-arm grasp rate (fraction of grasps where the selected arm is not the one a privileged oracle would choose) | Directly measures the identifiability failure the method targets. |
| Secondary metric | Stance rejection rate and task completion time | Quantifies the cost of the 'unidentifiable' escape hatch. |
| Baseline | MobileRUA (single-arm head-view mask) | Direct predecessor; tests the identifiability sub-claim. |
| Baseline | OWMM-Agent (unified VLM, no explicit certificate) | Tests whether explicit certificates beat implicit VLM feasibility. |
| Baseline | AC-DiT (whole-body diffusion, no occlusion label) | Tests whether occlusion conditioning matters beyond coordination. |
| Ablation-of-ours | OBC with occlusion label forced to `not hidden` | Removes the conditioning variable; isolates its contribution. |
| Ablation-of-ours | OBC with coverage threshold tau_cov = 0 (i.e., no observed-free fraction check) | Tests whether the coverage-conditioned certificate is necessary or whether naive carving suffices. |
| Calibration experiment | Compare occ_a to ground-truth arm occlusion fraction from simulator privileged state on 512 sampled stances; report Pearson correlation and mean absolute error | Validates the proxy's validity empirically. |

### Why this setup validates the claim

The central claim is that making the occlusion pattern an explicit conditioning variable, and letting the certifier return `unidentifiable` rather than assuming the non-selected arm infeasible, yields a bimanual stance/arm decision that is correct precisely where occlusion separates the two arms. BEHAVIOR-1K is the right dataset because its household tasks alternate cross-room search with bimanual manipulation, so a meaningful fraction of stances present one arm visible and the other hidden behind shelving, cabinet doors, or the robot's own torso — exactly the regime where the sub-claims diverge. MobileRUA tests the identifiability sub-claim directly: it is the mechanism we replace, so any gain over it on hidden-arm stances, with parity on fully-visible stances, is attributable to the occlusion label rather than to a general policy improvement. OWMM-Agent tests whether an implicit VLM feasibility judgement already captures the same information; if it does, the certifier is redundant. AC-DiT tests whether whole-body coordination alone, without an explicit occlusion label, can recover the same decisions. The ablation forcing the label to `not hidden` is the sharpest test: it keeps every other component (TSDF carving, joint statistic, decision table) and removes only the conditioning variable, so if the gain survives the ablation, the conditioning variable is not doing the work we claim. The coverage-threshold ablation (tau_cov = 0) tests whether the observed-free fraction check is the ingredient that makes the conditional certificate trustworthy, as the load-bearing assumption requires. Success rate split by occlusion-pattern subset is the right primary metric because the prediction is a *differential* one — a gain concentrated on hidden-arm stances — and a pooled success rate would average that signal away. The calibration experiment grounds the proxy: if occ_a does not correlate with ground-truth occlusion, the conditioning variable is measuring map sparsity rather than occlusion.

### Expected outcome and causal chain

**vs. MobileRUA** — On a case where the robot faces a cabinet and the target object sits behind a partially open door, MobileRUA projects the single arm's reachability mask onto the head view, sees the visible arm's shell as reachable, and implicitly treats the other arm as infeasible because it cannot represent a hidden-but-possibly-feasible arm; it therefore commits to the visible arm even when that arm's workspace is the more cluttered one. Our method instead labels the hidden arm's shell, carves it from the TSDF, checks the observed-free fraction ρ_a, and certifies it conditionally only if ρ_a ≥ tau_cov; if coverage is insufficient it returns `unidentifiable` and rejects the stance rather than committing. We expect a noticeable success-rate gap on hidden-arm stances and near-parity on fully-visible stances, with a reduction in wrong-arm grasp rate.

**vs. OWMM-Agent** — On a case where the instruction is open-ended and the VLM must decide which arm to use from multi-view frames, OWMM-Agent's implicit feasibility judgement is a learned prior over scene frames and does not expose a per-arm identifiability state, so under occlusion it silently produces a confident arm choice with no way to flag that the evidence was insufficient. Our method instead emits `unidentifiable` when the hidden shell's observed-free fraction is below tau_cov and rejects the stance rather than committing, trading a rejected stance for an avoided wrong-arm grasp. We expect fewer catastrophic wrong-arm selections on occluded stances, with a modest increase in stance rejections that shows up as slightly longer task completion but higher final success.

**vs. AC-DiT** — On a case where the mobile base must reposition and the two arms compete for overlapping free voxels near the torso, AC-DiT's mobility-to-body conditioning predicts whole-body actions from base motion representations but has no per-arm occlusion label, so when one arm is hidden its diffusion prior fills the hidden region with the training-distribution average rather than the current map's carved free space. Our method instead conditions the certificate on the measured occlusion pattern and the observed-free fraction, and certifies on the carved shell only when coverage is sufficient. We expect a gap concentrated on stances where one arm's workspace is occluded by a mapped surface, and parity where both arms are visible.

**vs. OBC with label forced to `not hidden` (ablation)** — On the same hidden-arm cabinet case, the ablated certifier skips the conditional branch and runs direct certification on the visible frame, so it certifies the hidden arm from partial evidence and produces a false `feasible` rather than a conditional one. This is the diagnostic that the conditioning variable, not the TSDF carving or the decision table, carries the gain. We expect the ablation to recover most of MobileRUA's behavior on hidden-arm stances, i.e. a gap between full OBC and the ablation that is roughly the size of the full OBC-versus-MobileRUA gap.

**vs. OBC with tau_cov = 0 (coverage ablation)** — On a hidden-arm stance where the shell is behind an unopened cabinet door and the TSDF has no observations of the interior, the coverage ablation carves the shell, finds mostly unobserved voxels, and because tau_cov = 0 it treats them as free and emits a confident `feasible` certificate that is an artifact of map sparsity. Full OBC instead computes ρ_a ≈ 0, returns `unidentifiable`, and rejects the stance. We expect the coverage ablation to show a higher wrong-arm grasp rate on hidden-arm stances, confirming that the observed-free fraction check is necessary for the conditional certificate to be trustworthy.

### What would falsify this idea

If OBC's gain over MobileRUA were uniform across occlusion-pattern subsets rather than concentrated on hidden-arm stances, or if the forced-`not hidden` ablation matched full OBC, then the occlusion label is not the causal ingredient and the central claim is wrong. A second falsifier: if OBC's `unidentifiable` rejections were dominated by stances that a ground-truth oracle also finds infeasible, the certifier is merely conservative rather than informative; and if the coverage ablation (tau_cov = 0) matched full OBC, the observed-free fraction check is not doing the work the load-bearing assumption requires.

## References

1. MobileRUA: An Agent Framework for Household Mobile Manipulation
