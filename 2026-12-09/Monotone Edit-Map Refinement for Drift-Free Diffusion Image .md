# Monotone Edit-Map Refinement for Drift-Free Diffusion Image Editing

## Motivation

Existing sparse-token editors such as Revelio (arxiv:2612.11698) predict the edit map in a single forward pass and then commit to it, so there is no mechanism that guarantees refining the map improves the fidelity–alignment trade-off; a mispredicted token set is locked in for the whole denoising trajectory and drift accumulates across multi-turn edits. The same structural gap recurs in AutoEdit (venue:neurips:2025:b48ba1ce5de6), whose RL controller adjusts hyperparameters against a scalar reward without any monotonicity condition linking successive decisions to a non-decreasing fidelity–alignment objective. The field's trajectory toward multi-turn, compute-proportional editing makes this residual gap binding: without a per-step acceptance criterion, editing-decision refinement can silently degrade content preservation while appearing to improve semantic alignment.

## Key Insight

A monotone-acceptance refinement policy on the sparse edit map is well-defined because the sparse editor's exact token-copy operation makes content preservation a closed-form function of the accepted token set, so each proposed expansion/contraction can be scored against a fidelity–alignment composite whose non-decrease is checkable before committing, turning map refinement into a monotone sequence rather than an unguarded forward prediction.

## Method

**What it is.** MERIT (Monotone Edit-map Refinement with Invariant Tokens) is a sequential wrapper around Revelio's sparse editor: given a source latent `x_src`, target prompt `p_t`, and a denoising schedule `{t_1..t_T}`, it produces an edit map `M_T ⊆ tokens` and a final latent `x_0`, where at each denoising step a refinement policy proposes `M' = M ∪ Δ_add` or `M' = M \ Δ_drop` and accepts `M'` only if a composite objective `J(M') ≥ J(M)` (monotone non-decrease). The load-bearing assumption is stated explicitly: **J(M) is a faithful, evaluable proxy for the true fidelity–alignment trade-off at every denoising step, such that a non-decrease in J(M) on the accepted token set implies non-degradation of content preservation and semantic alignment in the final image x_0.** This assumption is made concrete and testable by the calibration and verification steps below; it is not asserted as a theorem.

**How it works.**
```pseudocode
Input: x_src, p_t, steps T, init map M_0 = Revelio_map_predictor(x_src, p_t)
       candidate pool P = all latent tokens; step size k=8; margin eps=1e-3
       alpha=beta=0.5 (default; swept in Pareto analysis)
       calibration set C = 512 (source, prompt, ground-truth edit mask) triples from PIE-Bench train split

# --- Calibration of the composite (offline, once) ---
# Fit a linear probe on CLIP patch features to predict per-token edit membership
# using C; the probe outputs a scalar a_i in [0,1] for each token i.
# Compute the empirical correlation between J(M) and human/ground-truth fidelity-alignment
# on C; report Pearson r and Spearman rho. If r < 0.3, the composite is not discriminative
# and the method reports this as a failure mode (see block D).

for t in 1..T:
    # 1. Sparse editor forward on current map
    x_t = sparse_editor(x_src, p_t, M_{t-1}, t)
    # 2. Propose candidates from the map predictor's per-token scores
    s = map_predictor.token_scores(x_src, p_t, t)   # same repurposed DiT
    Δ_add  = top-k tokens in P\M_{t-1} by s
    Δ_drop = bottom-k tokens in M_{t-1} by s
    # 3. Composite objective (evaluated on actual sparse-editor output)
    #    A(M) = mean over marked tokens of a_i (patch-level alignment probe)
    #    F(M) = 1 - ||x_0(M) ⊙ (1 - 1_M) - x_src ⊙ (1 - 1_M)||_1 / ||x_src ⊙ (1-1_M)||_1
    #    where x_0(M) = sparse_editor(x_src, p_t, M, t)  (actual output, not exact copy)
    J(M) = alpha * A(M) - beta * (1 - F(M))
    # 4. Monotone acceptance
    for M' in {M_{t-1} ∪ Δ_add, M_{t-1} \ Δ_drop}:
        if J(M') ≥ J(M_{t-1}) + eps: M_t = M'; break
    else: M_t = M_{t-1}   # reject both, keep invariant
    # 5. Commit: copy unedited tokens exactly (sparse editor's copy operation)
    x_t = sparse_editor(x_src, p_t, M_t, t)
return M_T, x_0(M_T)
```
Hyperparameters: `k=8` candidate tokens per step (matched to Revelio's sparsity budget), `alpha=beta=0.5` default composite weights (swept in Pareto analysis), `eps=1e-3` monotone margin, `T` inherited from the base editor. Calibration set `C` = 512 PIE-Bench train examples; linear probe trained with logistic loss, 100 epochs, Adam lr=1e-3, weight decay 1e-4.

**Why this design.** We chose a *per-step monotone acceptance test* over AutoEdit's RL controller because the controller optimizes a scalar reward across denoising steps without any guarantee that successive decisions improve the fidelity–alignment trade-off, accepting the cost that MERIT cannot escape a locally bad initialization when both proposals are rejected (the map freezes). We chose *measured preservation on the actual sparse-editor output* over a learned fidelity head because Revelio's sparse editor copies unedited tokens verbatim in its copy operation, making `F(M)` a direct measurement of boundary leakage rather than a proxy, accepting the cost that global/distributed edits where no token set yields high `F` fall outside scope. We chose *both expansion and contraction proposals* over expansion-only because a single-forward-step predictor can over-mark tokens (Revelio's own limitation), accepting the cost of two sparse-editor evaluations per step (≈2× compute vs. Revelio's single pass, still 1.4–2× cheaper than full-token editing). A domain expert would not describe MERIT as a variant of AutoEdit: AutoEdit tunes *continuous hyperparameters* with PPO against a learned reward, whereas MERIT's acceptance rule is a *closed-form comparison of a set-valued edit map* whose preservation term is measured on the actual output — no reward model is trained.

**Why it measures what we claim.** `F(M) = 1 - ||x_0(M)⊙(1-1_M) - x_src⊙(1-1_M)||_1 / ||x_src⊙(1-1_M)||_1` measures *content preservation* because Revelio's sparse editor copies unedited tokens exactly in its copy operation, so the L1 residual on `M^c` is zero by construction and any nonzero value reflects only the sparse editor's boundary leakage; this assumption fails when the sparse editor's receptive field crosses the map boundary (convolutional/attention mixing), in which case `F` reflects boundary-mixing error rather than true content drift. `A(M) = mean_{i in M} a_i` measures *semantic alignment* because the linear probe on CLIP patch features is trained to predict per-token edit membership from the target prompt, so it varies with which tokens are marked; this assumption fails for fine-grained attribute edits (color, count) where the probe's training labels are noisy, in which case `A` reflects coarse scene-level semantics. The acceptance rule `J(M') ≥ J(M)` measures *monotone refinement of the fidelity–alignment trade-off* because `J` is a fixed linear composite of the two quantities above and the sparse editor is deterministic given `(x_src, p_t, M, t)`, so non-decrease in `J` is equivalent to non-decrease in the trade-off along the accepted trajectory; this assumption fails when `alpha, beta` are mis-set relative to the user's preference, in which case monotonicity holds for the wrong trade-off. The calibration step (Pearson r on C) directly tests whether `J` is discriminative; if r < 0.3, the method reports that the monotone test is monotone in a non-discriminative proxy.

## Contribution

(1) MERIT, a sequential monotone-acceptance refinement policy over sparse edit maps that converts Revelio's single-shot prediction into a certified non-decreasing sequence of fidelity–alignment composites, with an exact closed-form preservation term enabled by the sparse editor's token-copy invariant. (2) A design principle: when the editor's unedited-token operation is exact, preservation becomes a checkable function of the accepted set, so map refinement can be gated by a monotone rule rather than learned — decoupling refinement quality from predictor accuracy. (3) A multi-turn drift diagnostic that tracks cumulative `J` across turns and exposes when single-shot map prediction silently degrades content preservation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PIE-Bench (add/change/delete) | Standard add/change/delete editing benchmark with source fidelity labels |
| Primary metric | PSNR on unedited region vs. CLIP alignment | Directly tests the fidelity–alignment trade-off claim |
| Secondary metric | Pareto hypervolume of (F, A) over alpha/beta grid | Weight-free dominance relation for the trade-off |
| Baseline | Revelio (single-pass sparse editor) | Tests whether monotone refinement beats fixed predicted map |
| Baseline | Full-token DiT editor | Tests whether sparse-map gains survive without region skipping |
| Baseline | AutoEdit (RL hyperparameter tuning) | Tests closed-form set acceptance vs. learned scalar reward |
| Ablation-of-ours | MERIT expansion-only (no contraction) | Tests whether over-marking correction drives the gain |
| Ablation-of-ours | MERIT with fixed alpha=beta=0.5 vs. swept | Tests sensitivity to scalarization |
| Multi-turn test | 5 sequential edits on PIE-Bench | Measures cumulative unedited-region PSNR degradation |

### Why this setup validates the claim

The central claim is that a per-step monotone acceptance rule over a set-valued edit map improves the fidelity–alignment trade-off relative to a single predicted map, and does so specifically by correcting over-marking and boundary leakage. PIE-Bench is the right dataset because its add/change/delete structure gives ground-truth source regions, so the preservation term can be measured on tokens that should not change, not inferred. Revelio is the critical baseline: it isolates exactly the variable we change (fixed map vs. refined map) while holding the sparse editor, predictor, and schedule constant, so any gap is attributable to refinement rather than to backbone differences. The full-token editor tests whether the effect is an artifact of region skipping, and AutoEdit tests whether closed-form set acceptance beats a learned continuous controller. The expansion-only ablation is the diagnostic: if the gain comes from correcting over-marking, removing contraction should erase most of it. The primary metric pair (unedited-region PSNR plus CLIP alignment) is chosen because the claim is about a trade-off, and a single-sided metric would let a method win by sacrificing one side. The Pareto hypervolume over an alpha/beta grid (alpha, beta in {0.1,0.3,0.5,0.7,0.9} with alpha+beta=1) provides a weight-free dominance check, and the multi-turn test (5 sequential edits) measures cumulative drift, directly testing the drift-free claim.

### Expected outcome and causal chain

**vs. Revelio** — On a case where the predicted map over-marks a textured background region near the edit (e.g., adding an object onto a patterned surface), Revelio copies only its predicted map's complement, so the extra marked tokens are regenerated and drift from the source because the predictor has no feedback about whether marking them helped. MERIT instead observes that contracting the map raises `F(M)` while `A(M)` holds, accepts the contraction under the monotone test, and restores those tokens via exact copy. We expect a noticeable unedited-region PSNR gap concentrated on over-marking-prone subsets, with near-parity on clean single-object edits. On the Pareto hypervolume, MERIT should dominate Revelio across the alpha/beta grid, with the largest gap at high beta (fidelity-weighted) settings.

**vs. Full-token DiT editor** — On a case with a localized edit inside an otherwise unchanged scene, the full-token editor regenerates every token, so unedited content drifts and alignment gains come at the cost of global fidelity because nothing constrains the untouched region. MERIT's exact-copy complement pins unedited tokens by construction, so fidelity on the unedited region is preserved regardless of alignment pressure. We expect the largest fidelity gap on scenes with many static textured regions and a smaller but still positive alignment gap, since MERIT spends its denoising capacity only on marked tokens. In the multi-turn test, full-token editing should show the steepest cumulative PSNR degradation over 5 edits, while MERIT should show near-flat degradation.

**vs. AutoEdit** — On a case where the optimal hyperparameters differ sharply between early and late denoising steps, AutoEdit's PPO controller chases a learned scalar reward that mixes fidelity and alignment without a guarantee that each step's decision improves the true trade-off, so it can oscillate or settle on a locally good reward that misranks outputs. MERIT instead accepts a set change only when a closed-form composite over the measured preservation term strictly improves, so its trajectory is monotone by construction. We expect AutoEdit to show higher variance across edit types and MERIT to show steadier per-step improvement, with the gap widening on multi-step or attribute-heavy prompts. The calibration correlation (Pearson r on C) will be reported to quantify how discriminative J is; if r < 0.3, we will note that the monotone test is monotone in a non-discriminative proxy.

### What would falsify this idea

If MERIT's gain over Revelio were uniform across clean and over-marking-prone subsets rather than concentrated where the predicted map over-marks, the monotone-refinement mechanism would not be the cause. Likewise, if the expansion-only ablation matched full MERIT, the contraction half of the acceptance rule would be doing no work and the central claim would be wrong. Additionally, if the calibration correlation r < 0.3 and the Pareto hypervolume showed no dominance over Revelio, the composite J would be non-discriminative and the monotone guarantee would be vacuous.

## References

1. Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps
