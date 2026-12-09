# Certified Sparse Edit Maps via Test-Time Sufficiency Verification

## Motivation

Across image-editing diffusion models, each branch selects an editing locus — vital DiT layers (Stable Flow), quantized tokens (EditInfinity), atomic programs (IEAP), temporal frames (Frame2Frame), or sparse tokens (Revelio) — and implicitly assumes that this locus captures the full semantic transformation. Revelio in particular predicts a sparse edit map in one forward step and denoises only marked tokens, but its locality assumption is trained empirically on local edits and never certified, so distributed or global transformations silently leave the edit substrate and the sparse-editor kernel's correctness condition remains unverified. The root cause is structural: no branch has an explicit, checkable condition that the selected substrate is sufficient for the target change, so failures are undetectable at inference time rather than caught and repaired.

## Key Insight

The sensitivity of the edit objective to perturbations of unmarked tokens is a testable certificate of substrate sufficiency: if an unmarked token can be perturbed without changing the edit objective, it is causally irrelevant to the edit, and if it cannot, the sparse map is provably incomplete and must be densified — converting Revelio's unverified locality assumption into a per-instance checkable condition.

## Method

**What it is.** CASEM (Certified Adaptive Sparse Edit Maps) wraps Revelio's single-forward-step map predictor with a test-time sufficiency verifier. Inputs: source latent $z_0$, target prompt $c$, Revelio map predictor $P$, sparse editor $E$, and edit objective $\mathcal{L}_{edit}$ (CLIP-direction alignment plus masked reconstruction). Output: a certified sparse edit map $M^*$ and the edited latent produced by $E$ denoising only $M^*$.

**How it works.**

```pseudocode
1. M = P(z_0, c)                         # Revelio one-step sparse map
2. loop up to K_max=4 refinements:
3.     M_bar = complement(M)            # unmarked tokens
4.     sample S = {s_1..s_B}, B=32, s_i ~ Uniform(M_bar)
5.     for each s_i: z_0^(i) = z_0 with token s_i replaced by N(0, I)
6.     L_i = || L_edit(E(z_0^(i), c, M)) - L_edit(E(z_0, c, M)) ||
7.     certify(M) = [ max_i L_i <= tau ]   # tau = 0.02 * L_edit(E(z_0,c,M))
8.     if certify(M): break
9.     # densification: promote tokens whose single-token perturbation
10.    # most increased L_i into M, using a gradient-free score
11.    rank s_i by L_i descending; M = M ∪ {top-q tokens}, q = ceil(0.1*|M_bar|)
12.    re-run sparse editor E on the enlarged M to recompute L_edit
13. return M*, E(z_0, c, M*)
```

**Why this design.** We chose a finite-sample perturbation test over an analytic gradient-of-objective bound because the sparse editor's denoising kernel is non-differentiable through the map threshold, so a gradient certificate would require a surrogate that reintroduces the very locality assumption we are testing; the cost is that the certificate is statistical rather than exact, which we accept by fixing $B=32$ and reporting the sample-max as a conservative upper estimate. We chose to promote tokens by their single-token perturbation sensitivity rather than by re-running the full map predictor because the predictor is trained on local edits and would re-propose the same incomplete map, whereas sensitivity ranking directly targets the tokens that the current map fails to cover; the cost is that densification can overshoot the minimal sufficient set, which we bound by $K_{max}=4$ and a 10% growth rate. We chose to certify against the same $\mathcal{L}_{edit}$ used by the sparse editor rather than a held-out semantic metric because the sufficiency claim is about the editor's own objective surface, and a held-out metric would certify a different quantity; the cost is that a mis-specified $\mathcal{L}_{edit}$ yields a certificate for the wrong target, which we flag as a scope limitation. This differs from Revelio's fixed one-shot map and from region-skipping baselines that never test their substrate: an expert would not describe CASEM as a variant of Revelio because Revelio's map is a learned predictor with no inference-time correctness check, whereas CASEM's map is the output of a closed-loop test that can grow the substrate until a stated condition holds.

**Why it measures what we claim.** The sample-max perturbation sensitivity $\max_i L_i$ measures **substrate sufficiency** because the named assumption is that the edit objective is locally Lipschitz in unmarked-token values with a constant below $\tau$; under that assumption, a bounded perturbation of any unmarked token cannot move the objective beyond $\tau$, so the unmarked set is causally irrelevant to the edit. This assumption fails when the edit objective is itself computed through the sparse editor's masking, which can make an unmarked token appear irrelevant simply because the editor never reads it; in that case $\max_i L_i$ reflects the editor's masking artifact rather than true causal irrelevance, which is why we recompute $L_{edit}$ after each densification with the enlarged mask so the test is applied to the substrate actually used. The promotion ranking $L_i$ measures **which unmarked tokens are load-bearing for the target change** because the named assumption is that single-token perturbation sensitivity is monotone in the token's contribution to the edit; this assumption fails when two unmarked tokens are jointly necessary but individually redundant (a disjunctive edit), in which case the ranking reflects individual marginal contribution rather than joint necessity, and the certificate may still fail after $K_{max}$ refinements — a case we report as an uncertified edit rather than silently accept.

**Assumption A (explicit).** The certificate treats $\max_i L_i$ as a causal necessity test for unmarked tokens under two stated conditions: (A1) $\mathcal{L}_{edit}$ is locally Lipschitz in unmarked-token values with constant below $\tau$; (A2) single-token sensitivity is monotone in a token's joint contribution to the edit. Failure mode F: when A2 breaks — two unmarked tokens are jointly necessary but individually redundant (disjunctive edit) — the single-token ranking misses the pair and the certificate may fail after $K_{max}$ refinements; we report such cases as uncertified rather than accept them.

**Joint-perturbation test (disjunctive detection).** To detect failure mode F, after the single-token loop we add a joint probe: sample $B_{joint}=16$ disjoint pairs $(s_i, s_j)$ from $M_{bar}$ and replace both tokens with $N(0,I)$ simultaneously, computing $L_{ij} = \| \mathcal{L}_{edit}(E(z_0^{(ij)}, c, M)) - \mathcal{L}_{edit}(E(z_0, c, M)) \|$. If $\max_{ij} L_{ij} > \tau$ while $\max_i L_i \le \tau$, the certificate is marked uncertified and the pair with largest $L_{ij}$ is promoted into $M$ before the next refinement iteration. This joint probe is run only when the single-token certificate passes, adding at most $B_{joint}=16$ forward passes per refinement.

## Contribution

["A test-time sufficiency certificate for sparse edit maps that replaces Revelio's implicit locality assumption with a per-instance checkable condition based on unmarked-token perturbation sensitivity, together with a densification loop that grows the edit substrate when the certificate fails.", "A design principle for token-selective image editing: the edit substrate should be validated against the editor's own objective surface at inference time rather than fixed by a learned predictor, and the certificate's sample-max statistic provides a conservative and reproducible acceptance rule.", 'An analysis of when sparse edit maps are provably insufficient — specifically disjunctive edits where individually redundant tokens are jointly necessary — and a reporting protocol that marks such edits as uncertified rather than emitting them silently.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PIE-Bench add/change/delete subsets | Standard editing benchmark with localized edit regions |
| Primary metric | Edit-region success at matched compute (DT-compute ratio) | Directly tests sufficiency vs. cost tradeoff |
| Baseline | Revelio fixed one-shot map | Tests whether certification beats an unchecked map |
| Baseline | Prior region-skipping editors | Tests whether substrate is ever verified |
| Baseline | Full-token diffusion editor | Upper-bound quality reference, no sparsity |
| Ablation-of-ours | CASEM without densification (certify-only) | Isolates the value of the closed-loop growth step |
| Ablation-of-ours | CASEM without joint-perturbation test | Isolates the value of disjunctive detection |
| Ablation-of-ours | CASEM with $B=8$ and $B=64$ | Tests sensitivity to sample size $B$ |
| Ablation-of-ours | CASEM with $\tau=0.01$ and $\tau=0.04$ | Tests sensitivity to threshold $\tau$ |
| Synthetic control | Composited image with known edit region + known distractor region | Measures false-certification and false-rejection rates of the certificate |

### Why this setup validates the claim

The central claim is that Revelio's single forward-step map is sometimes insufficient, and that a closed-loop perturbation certificate can detect and repair those cases while keeping most of the compute savings. The Revelio fixed-map baseline tests the insufficiency sub-claim directly: if CASEM never certifies a larger map than Revelio proposes, the premise is empty. The prior region-skipping baselines test whether the gain comes specifically from certification rather than from region-skipping in general. The full-token editor anchors the quality ceiling so we can see whether certified sparse edits approach it. The certify-only ablation separates the verifier's detection role from the densifier's repair role; if gains appear only with densification, the certificate is doing diagnostic work but not repair, and that distinction is the point. The joint-perturbation ablation isolates the disjunctive-detection mechanism: if removing it does not change results on disjunctive edits, the joint probe is decorative. The $B$ and $\tau$ ablations test whether the certificate's behavior is stable across its two free parameters. The synthetic control provides ground-truth causal token sets, so we can directly measure whether $\max_i L_i$ separates causally relevant from irrelevant unmarked tokens, reporting false-certification rate (certificate passes when a load-bearing token is unmarked) and false-rejection rate (certificate fails when no load-bearing token is unmarked) as a function of $B$ and $\tau$. Edit-region success at matched compute is the right primary metric because a method that buys quality purely by editing more tokens is not certifying anything — it is just spending compute, and the compute-matched axis exposes exactly that confound; we additionally report wall-clock and DT-compute for CASEM including all $K_{max}$ perturbation forward passes and densification re-runs, and include a cost-matched variant that caps total forward passes to Revelio's budget.

### Expected outcome and causal chain

**vs. Revelio fixed one-shot map** — On a case where the target edit is disjunctive or spatially split (e.g., "make the sign red and remove the bird"), Revelio's predictor, trained on local edits, proposes a map covering the dominant region but misses the secondary one, so the sparse editor leaves the bird untouched and the edit silently fails. CASEM perturbs unmarked tokens, finds the bird's tokens produce large objective shifts, and densifies the map to include them; we expect a noticeable success-rate gap concentrated on multi-region and disjunctive edits, with near-parity on single-region edits.

**vs. Prior region-skipping editors** — On a case where the region proposal is plausible but incomplete (a partially occluded object whose visible part is skipped correctly but whose shadow region is not), these baselines never test their substrate, so the wrong shadow persists and content preservation degrades in a way their metrics do not localize. CASEM's certificate flags the shadow tokens as load-bearing and grows the map, so we expect a preservation-and-success advantage that appears specifically where region proposals are under-specified, not uniformly.

**vs. Full-token diffusion editor** — On a case with a large structural edit, the full-token editor achieves high fidelity but at full compute; CASEM should approach its edit-region success while retaining most of the sparse-compute savings. The predicted signal is a quality gap to full-token that shrinks as certification grows the map, with the compute ratio rising only modestly — i.e., CASEM sits near the full-token quality point at a fraction of its cost, and the certify-only ablation sits below it because it detects but cannot repair.

**vs. CASEM without joint-perturbation test** — On disjunctive edits where two unmarked tokens are jointly necessary but individually redundant, the single-token certificate passes (each token alone has small $L_i$) but the joint probe fails, so the no-joint variant silently accepts an incomplete map. We expect the joint-perturbation ablation to show lower success on the disjunctive subset, with near-parity on single-region edits.

**vs. CASEM with $B=8$ and $B=64$** — Smaller $B$ increases false-certification rate (misses load-bearing tokens) and larger $B$ reduces it at higher compute; we expect the synthetic control to show false-certification decreasing with $B$ and false-rejection increasing with $B$ at fixed $\tau$, with $B=32$ near the knee of the curve.

**vs. CASEM with $\tau=0.01$ and $\tau=0.04$** — Lower $\tau$ yields more densification (higher compute, fewer uncertified edits); higher $\tau$ yields less densification (lower compute, more uncertified edits); we expect the synthetic control to show false-certification increasing with $\tau$ and false-rejection decreasing with $\tau$, with $\tau=0.02$ balancing the two.

### What would falsify this idea

If CASEM's gain over Revelio is uniform across single-region, multi-region, and disjunctive subsets rather than concentrated on the multi-region/disjunctive cases where the predicted insufficiency occurs, the certification mechanism is not doing what we claim. Equivalently, if the certify-only ablation matches full CASEM, densification adds nothing and the closed loop is decorative; or if the synthetic control shows false-certification rate above 10% at $B=32$, $\tau=0.02$, the certificate does not separate causally relevant from irrelevant unmarked tokens.

## References

1. Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps
