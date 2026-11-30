# Divergence-Conditioned Distillation for RAG Re-Ranking via Online Density-Ratio Reweighting

## Motivation

Existing distillation objectives for RAG re-ranking assume a fixed functional form whose validity is never conditioned on how far the student's score distribution has drifted from the teacher's. The hybrid MSE + margin-ranking loss of the domain-specific RAG framework is defined entirely on teacher scores, while the privileged on-policy distillation analysis shows that a more informed teacher can assign incompatible credit to student-sampled tokens, dropping HotpotQA F1 by 2.05 and exposing that teacher-defined supervision is not closed under student-distribution shift. The structural root cause is that neither branch treats the distillation loss as a functional whose validity depends on teacher-student divergence, so supervision silently degrades exactly where the lightweight BERT student departs from the LLM teacher's ranking distribution.

## Key Insight

The distillation objective becomes closed under student-distribution shift once each teacher score is reweighted by a density ratio that measures how much of the teacher's supervision mass is reachable from the student's current score distribution, so supervision vanishes precisely where teacher and student distributions are incompatible rather than being propagated as if valid.

## Method

**What it is.** DRD (Density-Ratio Distillation) is a re-ranking distillation objective that takes as input teacher LLM relevance scores `s_T(q,d)`, student BERT scores `s_S(q,d)`, and retrieved candidate pairs `(q,d)`, and outputs a student update in which each teacher target is weighted by an online-estimated density ratio `w(q,d) = p_T(s_T) / p_S(s_S)` over the score distributions, so that supervision is attenuated where the student's ranking distribution is unreachable from the teacher's. The load-bearing assumption is stated explicitly: the marginal 1-D score-density ratio is treated as a measure of pair-level reachability, i.e., a teacher score in a region of low student density is assumed to be supervision the student cannot currently represent, so attenuating it removes unlearnable mass rather than the informative residual. This assumption is tested directly by the synthetic ground-truth experiment and the smoothness diagnostic described in the experiment section.

**How it works.**
```pseudocode
Input: pairs {(q,d)}, teacher scores s_T, student scores s_S (current params θ)
Hyperparams: bandwidth σ=0.1, EMA decay λ=0.9, clip w∈[0.05, 5.0], margin m=0.3, β=1.0, ε=1e-6

for each training step:
  # 1. Online density-ratio estimate (nonparametric, no extra network)
  for each pair i:
     p_T(s_T_i) = (1/N) Σ_j K((s_T_i - s_T_j)/σ)      # teacher score KDE, Gaussian K
     p_S(s_S_i) = (1/N) Σ_j K((s_S_i - s_S_j)/σ)      # student score KDE, Gaussian K
     w_i = clip( p_T(s_T_i) / (p_S(s_S_i) + ε), 0.05, 5.0 )   # density ratio
     w_i = λ * w_i_prev + (1-λ) * w_i                 # EMA smoothing
  # 2. Divergence-conditioned hybrid loss
  L_mse   = Σ_i w_i * (s_S_i - s_T_i)^2
  L_rank  = Σ_(i,j) w_i * w_j * max(0, m - (s_S_i - s_S_j) * sign(s_T_i - s_T_j))
  L       = L_mse + β * L_rank                        # β=1.0
  # 3. Update student BERT via gradient descent on L
  θ ← θ - η ∇_θ L
```
The density ratio is estimated fresh each step from the current student's score distribution (a KDE over the minibatch), so `w_i` is a function of the student's own evolving distribution — the objective is a moving functional of `p_S`, not a fixed loss. The KDE uses a Gaussian kernel with bandwidth σ=0.1 on scores that are min-max normalized to [0,1] per minibatch before density estimation; the same normalization is applied to teacher and student scores so the ratio is scale-invariant. Minibatch size N is fixed at 64 for all density-ratio estimates.

**Why this design.** We chose an online nonparametric KDE density ratio over a learned discriminator head because a learned head would itself need to be trained against a shifting student distribution, reintroducing the same non-closure we are trying to remove, accepting the cost that KDE is sensitive to bandwidth `σ` and minibatch size. We chose to weight both the MSE term and the pairwise margin-ranking term rather than only the pointwise term because the ranking loss is where teacher-student incompatibility manifests as flipped pairwise preferences, accepting that the product `w_i * w_j` can over-suppress pairs when both endpoints drift. We chose EMA smoothing with decay `λ=0.9` over raw per-step ratios because the student distribution moves gradually and raw ratios inject high-variance gradients, accepting a small lag between the estimated and true ratio. Crucially, a domain expert would NOT describe this as a variant of the hybrid MSE + margin-ranking loss from the domain-specific RAG framework: that loss is a fixed functional of teacher scores, whereas DRD's loss is a functional of the ratio between teacher and student score densities, so the gradient each pair receives is scaled by a quantity that does not exist in the baseline. Nor is it a variant of privileged OPD: OPD reweights by the teacher's scoring of student tokens, while DRD reweights by the divergence between the two score distributions themselves, which is computed without any privileged answer access.

**Why it measures what we claim.** The density ratio `w_i = p_T(s_T_i)/p_S(s_S_i)` measures the *reachability* of the teacher's supervision from the student's current distribution because, under the assumption that the student's score distribution is a smooth deformation of the teacher's, the ratio is the Radon–Nikodym derivative of the teacher measure with respect to the student measure, so down-weighting high-ratio pairs is equivalent to discarding supervision mass the student cannot currently represent; this assumption fails when the student's score distribution is multimodal in a way the KDE bandwidth smooths away, in which case `w_i` reflects local density mismatch rather than global reachability. The EMA-smoothed ratio `λ w_prev + (1-λ) w` measures *distributional drift* between consecutive student checkpoints because under a slowly-varying student the EMA is a consistent estimator of the current ratio, and this assumption fails when the student's distribution shifts abruptly (e.g., after a learning-rate warmup), in which case the smoothed ratio lags and over-weights stale supervision. The clipped ratio `clip(w, 0.05, 5.0)` measures *bounded supervision validity* because the clip caps the influence of any single pair whose ratio estimate is dominated by KDE noise, and this assumption fails when a genuinely unreachable pair has a true ratio above the clip ceiling, in which case it receives more weight than its reachability warrants. The product `w_i * w_j` in the ranking term measures *pairwise compatibility* of supervision because both endpoints must be reachable for a preference to be learnable, and this assumption fails when one endpoint is reachable and the other is not, in which case the product suppresses a preference that is partially learnable. The smoothness assumption is tested by the diagnostic in the experiment section: per-split student score histograms are plotted at convergence, and if the unreachable split is multimodal while the KDE bandwidth smooths it, the ratio is measuring local density noise rather than reachability.

## Contribution

(1) A divergence-conditioned distillation objective, DRD, that replaces the fixed hybrid MSE + margin-ranking loss with an online density-ratio reweighting of both pointwise and pairwise teacher supervision, making the loss a moving functional of the student's own score distribution. (2) The finding that reweighting by teacher-student score-density ratio attenuates supervision where the lightweight student's ranking distribution is unreachable from the teacher's, operationalizing the reachability concept that prior on-policy distillation analysis identified only descriptively. (3) A reproducible recipe for estimating the density ratio nonparametrically from minibatch score KDEs with EMA smoothing and clipping, requiring no auxiliary discriminator network.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|------|--------|-----------|
| Dataset | Multi-hop QA (HotpotQA + domain power corpus) | Both expose teacher-student score divergence |
| Primary metric | Ranking quality on reachable-vs-unreachable pair split | Isolates where density ratio should act |
| Baseline 1 | Fixed hybrid MSE + margin-ranking KD (domain RAG framework) | Tests value of density-ratio weighting over static loss |
| Baseline 2 | Privileged on-policy distillation (OPD) | Tests divergence-weighting vs token-scoring weighting |
| Baseline 3 | Unweighted MSE + margin-ranking (no w) | Controls for hybrid loss alone |
| Ablation-of-ours | DRD with w_i held constant at 1.0 | Removes the density-ratio mechanism only |
| Diagnostic | Synthetic ground-truth density experiment | Measures KDE ratio bias against known p_T, p_S |
| Diagnostic | Per-split student score histograms at convergence | Tests the smoothness assumption behind reachability |

**Reachable/unreachable split definition (pre-registered).** The split is defined once, before any DRD training run, using the student checkpoint at the end of a 1-epoch warmup with the fixed hybrid loss (no density weighting), bandwidth σ=0.1, and threshold τ=1.0 on the density ratio. A pair is *unreachable* if its pre-registered w_i > τ and *reachable* otherwise. The split is frozen and reused for all baselines and ablations; sensitivity of the split to σ ∈ {0.05, 0.1, 0.2} and τ ∈ {0.5, 1.0, 2.0} is reported as a separate table, and the decisive constant-weight ablation is evaluated on the pre-registered split only.

**Synthetic ground-truth diagnostic.** We construct a synthetic score dataset where p_T and p_S are known mixtures of Gaussians (bimodal, matching the relevant/irrelevant cluster structure of re-ranker scores), draw N=64 scores per step, and compute the KDE ratio with σ=0.1. We report mean absolute error between the estimated w_i and the true density ratio as a function of N ∈ {16, 32, 64, 128} and σ ∈ {0.05, 0.1, 0.2}, establishing the estimator's bias before it is used as a supervision weight.

### Why this setup validates the claim

DRD claims that weighting teacher supervision by the teacher-to-student score density ratio improves re-ranking distillation precisely on pairs whose teacher targets are unreachable from the student's current score distribution. The design tests that claim by splitting evaluation into reachable and unreachable pair subsets, defined by the density ratio computed at a pre-registered warmup checkpoint with fixed σ=0.1 and τ=1.0, so the split cannot be tuned post hoc. If DRD's mechanism works as argued, gains must concentrate on the unreachable subset, where the fixed-loss baselines over-commit supervision. The fixed hybrid-loss baseline tests whether static weighting is insufficient; the privileged OPD baseline tests whether token-scoring reweighting captures the same signal as score-distribution divergence; the unweighted ablation isolates the hybrid loss from the weighting. The constant-weight ablation is the decisive control: it preserves every other component (KDE machinery, EMA, clipping, hybrid loss) so any gap between it and full DRD is attributable to the density ratio itself, not to the surrounding implementation. The synthetic ground-truth diagnostic tests whether the KDE ratio is a usable estimator at all, and the per-split score histograms test whether the smoothness assumption holds on the real data. Ranking quality on the split subsets is the right metric because the claimed effect is a reweighting of pairwise preferences, which aggregate ranking metrics would dilute.

### Expected outcome and causal chain

**vs. Fixed hybrid MSE + margin-ranking KD** — On a case where the teacher assigns high scores to a cluster of domain-specific candidates whose score scale the student's BERT encoder cannot yet produce, the baseline applies full MSE and margin gradients to every pair, so it pushes the student toward targets it cannot represent and flattens its learned ranking. Our method instead attenuates those high-ratio pairs through `w_i`, concentrating gradient mass on reachable pairs, so we expect a clear gap on the unreachable subset and rough parity on the reachable subset. If the synthetic diagnostic shows the KDE ratio bias exceeds the clip range at N=64, this expected gap is not attributable to the ratio and the claim is unsupported.

**vs. Privileged on-policy distillation (OPD)** — On a case where gold evidence makes the teacher confidently correct but assigns credit to student tokens in a way incompatible with the student's current scoring geometry, OPD reweights by teacher scoring of sampled tokens and thus amplifies incompatible credit, degrading F1. Our method instead reweights by the ratio of score densities, which is computed without privileged access and directly flags distributional mismatch, so we expect DRD to avoid the OPD regression on evidence-rich instances while matching OPD on evidence-poor ones.

**vs. Unweighted MSE + margin-ranking (no w)** — On a case where a small set of outlier pairs dominates the minibatch loss because their teacher-student score gap is large, the unweighted baseline lets those outliers steer the student's ranking and destabilizes pairwise margins. Our method instead clips and down-weights those pairs via `w_i`, so we expect lower variance in pairwise ranking across steps and a modest but consistent edge on the unreachable subset, with little difference on clean pairs.

**vs. Constant-weight ablation (w_i = 1.0)** — This is the decisive control. If DRD's gain over this ablation is uniform across reachable and unreachable subsets, the density ratio is acting as generic regularization rather than reachability-conditioned supervision. We expect the gap to be concentrated on the pre-registered unreachable subset; a uniform gap falsifies the central claim.

### What would falsify this idea

If DRD's gain over the constant-weight ablation is uniform across reachable and unreachable subsets rather than concentrated on the unreachable subset, the central reachability claim is wrong and the density ratio is acting as generic regularization. Equally, if the gain vanishes when the KDE bandwidth is varied within a plausible range, or if the synthetic diagnostic shows the KDE ratio bias is comparable to the clip range at N=64, the mechanism is bandwidth artifact rather than density-ratio signal.

## References

1. More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation
