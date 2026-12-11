# Closure-Certified Sparse Editing: Runtime-Verified Token Coverage for Global and Local Diffusion Edits

## Motivation

Sparse inference for diffusion editors such as SLICE (Edit What Matters) achieves its speedup by assuming that most image tokens are edit-irrelevant, so a velocity-difference plus spatial-consistency rule can select a small token set and skip the rest. This assumption is structurally load-bearing and unverified: the velocity criterion has no invariant guaranteeing that the selected set is closed under the edit's support, so when an edit spans most of the image the method silently drops edit-relevant tokens and its measured drift correction is the only, after-the-fact, signal that something went wrong. The field's trajectory toward sparse/adaptive inference therefore needs a runtime certificate of selection completeness rather than a hard local-concentration prior, because every efficiency gain in this family is purchased by exactly the assumption that global edits violate.

## Key Insight

The residual velocity mass on unselected tokens, measured against a coarse full-token probe, is a computable upper-bound proxy for edit support leakage only when the probe's resolution is sufficient to resolve the edit's spatial frequency — so a resolution-adaptive closure certificate converts SLICE's unverifiable locality prior into a decidable, threshold-triggered densification decision.

## Method

**What it is.** ClosureCert-SLICE takes a pretrained diffusion editor (Qwen-Image-Edit or FLUX.1 Kontext), a source image, and an edit instruction, and produces an edited image while emitting a per-step *closure certificate*: a scalar residual r_t that measures how much edit-relevant velocity mass lies outside SLICE's selected sparse token set. When r_t exceeds a threshold τ, the step escalates to a denser token partition instead of running the sparse schedule blindly. The certificate is computed from a two-resolution probe (coarse 8×8 and fine 16×16 pooled grids) and passes only if the residual is below τ at both resolutions, so that fine-grained edits that alias at the coarse resolution are caught by the finer probe.

**How it works.**

```pseudocode
INPUT: editor E, source x0, edit prompt p, steps T
HYPER: probe_res_coarse = 8x8 grid, probe_res_fine = 16x16 grid, τ = 0.15, τ_hi = 0.35, K_refresh = 4

for t in 1..T:
    # 1. SLICE sparse selection (inherited)
    S_t = SLICE_select(E, x_t, x0, p)          # velocity-diff + spatial consistency
    U_t = all_tokens \ S_t

    # 2. Two-resolution global-edit sensitivity probe (NEW)
    #    Run E once on a coarse 8x8 pooled token grid and once on a fine 16x16 pooled token grid
    #    over ALL tokens, at the same t, and upsample each velocity field back to token grid.
    v_probe_coarse = upsample(E.velocity(pool_8x8(x_t), p))
    v_probe_fine   = upsample(E.velocity(pool_16x16(x_t), p))

    # 3. Closure residual on unselected tokens at each resolution (NEW)
    #    velocity that would reconstruct source vs. probe velocity
    delta_coarse = |v_probe_coarse[U_t] - v_reconstruct_source[U_t]|
    delta_fine   = |v_probe_fine[U_t]   - v_reconstruct_source[U_t]|
    r_t_coarse = sum(delta_coarse * area(U_t)) / sum(|v_probe_coarse| * area(all))   # normalized
    r_t_fine   = sum(delta_fine   * area(U_t)) / sum(|v_probe_fine|   * area(all))   # normalized

    # 4. Certificate decision (NEW)
    #    PASS only if residual is below τ at BOTH resolutions
    if r_t_coarse <= τ and r_t_fine <= τ:
        mode = SPARSE                       # certificate PASS
    elif max(r_t_coarse, r_t_fine) <= τ_hi:
        mode = HIERARCHICAL                 # coarse-to-fine partition
        S_t  = S_t ∪ top_quartile(max(delta_coarse, delta_fine))  # add highest-residual tokens
    else:
        mode = DENSE                        # certificate FAIL -> full step

    # 5. Execute step in chosen mode, reuse SLICE drift correction
    x_{t-1} = E.step(x_t, S_t if mode!=DENSE else all_tokens, p)
    if t % K_refresh == 0: refresh SLICE drift correction from dense eval

    emit certificate (t, r_t_coarse, r_t_fine, mode)
return x_0, certificates
```

**Why this design.** We chose a *two-resolution pooled probe over all tokens* rather than a second sparse selection because the certificate must be closed under the full token set by construction; a second sparse rule would inherit the same locality assumption it is meant to test, accepting the cost that the probe adds two low-resolution forward passes per step. We chose a *normalized residual r_t* (mass of unselected velocity difference divided by total probe mass) over a raw max-difference because normalization makes τ transferable across edit magnitudes and editors, accepting the cost that very small global edits may be under-flagged. We chose a *three-level escalation ladder* (sparse → hierarchical → dense) rather than a binary fallback because SLICE's own drift-correction machinery already tolerates moderate error, so escalating to full density whenever r_t>τ would forfeit the efficiency gain on borderline edits; the cost is two thresholds to tune. We chose *periodic drift-correction refresh at K=4* to stay coupled to SLICE's existing mechanism, accepting that the certificate and the drift correction are not jointly optimized. A domain expert would not describe this as "SLICE plus a probe": SLICE's dense evaluations are used *after* sparse steps to correct drift, whereas our probe runs *before* the step and gates the token set itself, so the two use the same primitive for opposite causal roles (correction vs. certification).

**Why it measures what we claim.** The normalized residual `r_t` measures *edit-support leakage outside the selected set* because the named assumption is that the pooled velocity field at each resolution is a low-pass approximation of the true per-token velocity, so any edit-relevant high-frequency component missed by pooling is bounded by the pooling kernel's bandwidth; this assumption fails when the edit is a fine-grained local change (e.g., changing one word on a sign) whose support is narrower than the coarse 8×8 cell, in which case r_t_coarse reflects cell-average motion and under-reports the true leakage. The two-resolution consistency check (PASS only if both r_t_coarse and r_t_fine are below τ) measures *whether the edit's spatial frequency is resolvable at the coarse resolution* because the assumption is that if the edit is resolvable at 8×8, then the fine 16×16 probe will not reveal additional leakage; this assumption fails when the edit has high-frequency content that aliases at 8×8 but is captured at 16×16, in which case the fine probe catches the leakage and the certificate correctly fails. The escalation threshold τ measures *when sparse selection is unsafe* because the assumption is that SLICE's drift correction can absorb residuals below τ without quality loss, an assumption calibrated on held-out local edits; it fails when the editor's drift is non-stationary across steps, in which case τ is a conservative over-estimate of safe residual. The hierarchical top-quartile augmentation measures *recovery of dropped edit-relevant tokens* because the assumption is that the highest-residual unselected tokens are the ones the sparse rule missed; it fails when residual is diffuse (global recolor) and top-quartile selection is arbitrary, in which case the method correctly falls through to DENSE via τ_hi.

## Contribution

(1) A runtime closure certificate for sparse diffusion editing that converts SLICE's unverifiable locality prior into a per-step, threshold-decidable residual over unselected tokens, using a single coarse pooled probe whose resolution is the certificate's bandwidth parameter. (2) A three-level adaptive densification ladder (sparse → hierarchical top-quartile augmentation → dense) whose thresholds are calibrated to SLICE's existing drift-correction tolerance, giving a principled efficiency/quality operating curve for global versus local edits. (3) A certificate trace emitted alongside edited images, enabling per-step diagnosis of when and where sparse editing fails on global edits — a diagnostic that SLICE's post-hoc drift measurement cannot provide.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Local-edit benchmark (SLICE setting) | Matches sparse-selection regime where leakage risk lives |
| Primary metric | Edit-quality at matched H100 speedup | Couples quality to efficiency, not either alone |
| Baseline | Dense Qwen-Image-Edit / FLUX.1 Kontext | Upper-bound quality, lower-bound speed |
| Baseline | Vanilla SLICE (no certificate) | Tests whether gating adds anything over inherited schedule |
| Baseline | Binary-fallback SLICE (dense iff r_t>τ) | Tests whether the hierarchical rung earns its keep |
| Ablation-of-ours | No-probe (fixed sparse schedule, same K_refresh) | Isolates the certificate's contribution from drift refresh |
| Ablation-of-ours | Single-resolution probe (coarse 8×8 only) | Tests whether the two-resolution consistency check is necessary to avoid false PASS on fine-grained edits |

### Why this setup validates the claim

The central claim is that SLICE's sparse token selection leaks edit-relevant velocity on a predictable subset of edits, and that a pre-step closure certificate can detect and repair that leakage at lower cost than always running dense. The dataset choice matters because the claim is only meaningful on local edits, where SLICE's locality assumption is load-bearing; global recolors would trivially fail the certificate and say nothing. Vanilla SLICE is the decisive baseline: if our method does not beat it on quality at comparable speed, the certificate is decorative. The binary-fallback baseline isolates the three-rung ladder's contribution, testing the specific design bet that moderate residuals should escalate to hierarchical rather than dense. The no-probe ablation tests whether the gain comes from the certificate itself or merely from the periodic dense refresh, which vanilla SLICE already performs. The single-resolution probe ablation directly tests the load-bearing assumption: if the coarse-only probe matches the two-resolution certificate, then the fine probe is unnecessary overhead; if the coarse-only probe exhibits false PASS on fine-grained edits (as predicted by aliasing), the two-resolution check is validated. Edit-quality at matched speedup is the right metric because a quality-only comparison would reward the dense baseline and a speed-only comparison would reward sparse schedules; only the joint operating point reveals whether the certificate buys quality per unit compute. Together these form a falsifiable test: the certificate must produce a quality gain concentrated where leakage is predicted, not uniformly.

### Expected outcome and causal chain

**vs. Vanilla SLICE (no certificate)** — On a case where the edit changes one word on a small sign, SLICE's velocity-difference selection drops tokens whose contribution is below its spatial-consistency threshold, so the sign text renders partially or with the wrong glyph because the dropped tokens carry exactly the fine-grained edit signal. Our method instead detects elevated r_t_fine on the unselected sign tokens via the fine 16×16 probe's residual mass (the coarse 8×8 probe may under-report, but the fine probe catches it), escalates to hierarchical, and re-adds the top-quartile residual tokens before the step executes. We expect a visible quality gap on fine-grained text and small-object edit subsets, with near-parity on large-region edits where SLICE already selects the full support.

**vs. Binary-fallback SLICE** — On a case with a moderate, spatially spread edit such as changing a garment color across a partially occluded body, the binary rule trips r_t>τ and escalates to full dense every step, recovering quality but forfeiting the speedup because its single threshold cannot distinguish mild leakage from severe. Our method instead routes this case through the hierarchical rung, adding only the highest-residual tokens and preserving most of the sparse savings, so we expect comparable quality to the binary baseline but a clear speed advantage on this moderate-edit subset, with parity on the extreme subsets where both fall to dense.

**vs. Dense Qwen-Image-Edit / FLUX.1 Kontext** — On any edit, the dense baseline produces the reference-quality output at full per-step cost because it processes every token at every denoising step. Our method instead matches that quality on the subsets where the certificate passes or escalates correctly, and should approach it on the hierarchical subset, so we expect quality parity within noise on most edits while retaining a substantial fraction of SLICE's speedup, with the residual gap concentrated on edits whose support is narrower than the fine probe's pooling cell (16×16).

**vs. Single-resolution probe (coarse 8×8 only)** — On fine-grained edits (e.g., one word on a sign), the coarse-only probe averages away the edit signal and produces a false PASS, so the method runs sparse and drops the edit-relevant tokens, yielding quality similar to vanilla SLICE. Our two-resolution certificate catches the leakage at 16×16 and escalates, so we expect a clear quality advantage on the fine-grained subset, with negligible difference on large-region edits where both probes agree.

### What would falsify this idea

If our quality gain over vanilla SLICE is uniform across edit subsets rather than concentrated on fine-grained and small-support edits where the leakage mechanism predicts failure, then the certificate is not detecting edit-support leakage and the central causal claim is wrong. Equally fatal: if the no-probe ablation matches our method, the gain comes from drift refresh rather than certification, and the probe is unnecessary overhead; or if the single-resolution probe matches the two-resolution certificate, then the fine probe adds no value and the load-bearing assumption of coarse-probe sufficiency is not actually violated in practice.

## References

1. Edit What Matters: Context-Aware Sparse Inference for Visual Editing
