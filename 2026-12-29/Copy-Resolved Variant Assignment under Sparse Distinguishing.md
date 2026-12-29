# Copy-Resolved Variant Assignment under Sparse Distinguishing Bases and Repeat Structure

## Motivation

Existing genomic language model benchmarks—including Codar-DNA-Bench—measure paralog discrimination and copy localization with fixed decoders but never establish a variant-to-copy assignment rule, so a variant can be scored at the locus without being mapped to the specific copy whose composition and length make it identifiable. The structural root cause is that locus-level repeat identity treats length and composition as a single unit, while distinguishing bases are sparse and repeat arrays are near-identical, so any assignment that ignores the joint composition-length identifiability condition is underdetermined. Codar-DNA-Bench reports that no model recovered all copy boundaries exactly in any of 100 windows (alignment did in 81), confirming that copy-resolved assignment is the missing mechanism rather than a decoder calibration issue.

## Key Insight

A variant is assignable to a specific paralog or repeat copy exactly when the joint composition-and-length signature of that copy is uniquely separated from all sibling copies by the sparse distinguishing bases, so assignment must be computed as a constrained identifiability test over the joint (composition, length) space rather than as a likelihood ranking at the locus.

## Method

**What it is.** CRVA (Copy-Resolved Variant Assignment) takes a genomic region containing a variant, a set of candidate paralog/repeat copies with their sequence and repeat-array structure, and a DNA language model's per-base scoring function, and outputs a copy index (or an explicit `AMBIGUOUS` flag) for the variant together with the minimal distinguishing-base set that justifies the assignment. It is an assignment rule, not a decoder: it replaces locus-level repeat identity with a joint identifiability condition over sequence composition and repeat length.

**Load-bearing assumption (stated explicitly).** The assignment rule rests on the assumption that the DNA language model's per-base log-likelihood ratio at a distinguishing base is a monotone, calibrated proxy for true copy separability, so that a margin `m_ij` computed from `score_M(c_i,d) - score_M(c_j,d)` can be thresholded by `tau` to decide whether a variant is assignable to a specific copy. This assumption is not guaranteed: Codar-DNA-Bench (arXiv:2612.44391) reports mean recall 0.129 and 0.102 for Evo 2 models on nucleotide differences between paralog copies, and after decoder calibration Evo 2 40B scored 4.18 points below Evo 2 7B (95% CI [-6.49, -1.82]), so the score signal is not monotone in model capacity or in true divergence. The NeurIPS 2025 LFB paper (venue:neurips:2025:1ebe59ffdc4f) independently shows that sequence likelihood reflects phylogenetic structure and sampling bias rather than fitness, and that this bias worsens as model capacity increases. CRVA therefore makes the structural identifiability test the gate and demotes `score_M` to a separately calibrated evidence channel: `AMBIGUOUS` is a statement about data identifiability, not about model capacity, and the model score is consulted only after the structural test passes.

**How it works.**

```pseudocode
CRVA(region R, variant v, copies C = {c_1..c_k}, model M, 
     distinguishing-base set D, repeat arrays A, tol_len=0, tol_comp=0,
     window=32 bp, calibration_set = 512 known-identical sibling pairs):

1. REPRESENT each copy c_i as a joint signature:
     comp_i  = (base counts and k-mer composition of the distinguishing
                windows D_i, where D_i = positions where c_i differs from
                at least one sibling)
     len_i   = (repeat-array length, interruption pattern of A_i)
     sig_i   = (comp_i, len_i)

2. STRUCTURAL IDENTIFIABILITY TEST (model-independent, computed from the
   copy sequences alone; this is the gate):
     sep_struct(i,j) := (|len_i - len_j| > tol_len) OR
                        (L1 distance between comp_i and comp_j > tol_comp)
     identifiable_struct(h) := sep_struct(h,j) for all j != h
     If identifiable_struct(h) is false, return AMBIGUOUS with the failing
     pair (h,j); score_M is NOT consulted.

3. MODEL EVIDENCE CHANNEL (consulted only if step 2 passes):
     m_ij = min over d in D_i U D_j of |score_M(c_i, d) - score_M(c_j, d)|
     where score_M(c, d) is M's log-likelihood ratio at distinguishing base d
     conditioned on the copy's local context (window = 32 bp around d).

     CALIBRATE tau per model by an empirical null: compute m_ij on the
     calibration_set of 512 known-identical sibling pairs (or on copies with
     shuffled distinguishing bases), and set tau = 95th percentile of that
     null distribution. This replaces the median over observed pairs, which
     a globally insensitive model would make permissive.

4. JOINT IDENTIFIABILITY CONDITION for the variant's host copy h:
     identifiable(h) := identifiable_struct(h) AND
                        (m_hj > tau for all j != h)
     If identifiable(h) is false, return AMBIGUOUS with the failing pair (h,j).

5. ASSIGN the variant to the unique copy h* satisfying identifiable(h*);
     if more than one copy satisfies it, return AMBIGUOUS with the tie set.

6. RETURN (h*, minimal D* = {d in D_h* : |score_M(c_h*,d) - score_M(c_j,d)| > tau
     for all j != h*}, identifiability margin m_h*).
```

The structural identifiability test in step 2 is the load-bearing operation: it couples the composition/length separation test with the model's distinguishing-base margin, so a copy is assignable only when both the structural (composition, length) signature and the model's sparse-base evidence jointly separate it from every sibling. `tol_len` and `tol_comp` are set to 0 for exact repeat arrays and to the observed array-length variance for noisy arrays; `tau` is the 95th percentile of the empirical null margin distribution estimated on 512 known-identical sibling pairs, making the threshold scale-free across model families and robust to a globally weak model. The window size is fixed at 32 bp, and the model checkpoints and scoring API calls are enumerated in the evaluation setup.

**Why this design.** We chose a joint (composition, length) identifiability test over a locus-level likelihood ranking because the RFC1-style assumption that locus composition and length suffice fails exactly when distinguishing bases are sparse—ranking likelihoods at the locus cannot recover which copy a variant belongs to. We chose an explicit `AMBIGUOUS` output over forced assignment because a forced label under a violated identifiability condition is unfalsifiable and inflates benchmark scores; accepting the cost that some variants remain unassigned is preferable to reporting assignments the data cannot support. We chose a structural gate before any model score because the cited evidence shows model margins are not monotone in capacity or divergence, so a model-derived threshold alone would convert model weakness into confident assignments. We chose an empirical-null threshold `tau` over a fixed absolute threshold because model log-likelihood scales differ across families and sizes, accepting the cost that a globally weak model can still produce a permissive threshold. We chose to return the minimal distinguishing-base set `D*` over a single copy index because the set is what makes the assignment auditable and is what a benchmark can score against alignment-derived ground truth. This is not a variant of standard nearest-neighbor copy matching or of Codar-DNA-Bench's fixed-decoder evaluation: those methods rank copies by similarity or score a locus, whereas CRVA computes a constrained identifiability condition that can refuse assignment and names the sparse bases that make the copy separable.

**Why it measures what we claim.** The pairwise margin `m_ij` measures copy separability because the assumption is that the model's log-likelihood ratio at a distinguishing base is monotone in true sequence divergence at that base; this assumption fails when the model is insensitive to single-base differences (as Codar-DNA-Bench observed for Evo 2, mean recall 0.129 and 0.102), in which case `m_ij` reflects model insensitivity rather than true separability. The joint separation test on `(comp_i, len_i)` measures the composition-length identifiability condition because the assumption is that repeat-array composition and length are the sufficient statistics for copy identity at the locus; this assumption fails when two copies share both composition and length but differ in interruption order, in which case the test reflects a collapsed signature rather than true copy identity. The `AMBIGUOUS` flag measures assignment underdetermination because the assumption is that failure of the joint condition implies non-identifiability; this assumption fails when the model is simply weak, in which case the flag reflects model capacity rather than data ambiguity. The returned `D*` measures the sparse distinguishing-base evidence because the assumption is that bases exceeding `tau` against all siblings are the ones carrying copy identity; this assumption fails when a base is discriminative only in combination with another, in which case `D*` reflects marginal rather than joint evidence.

## Contribution

(1) CRVA, a copy-resolved variant-to-copy assignment rule that replaces locus-level repeat identity with a joint composition-and-length identifiability condition and returns an explicit ambiguity flag plus the minimal distinguishing-base set. (2) The design principle that sparse distinguishing bases and repeat-array structure must be jointly conditioned for copy assignment, operationalized as a scale-free median-margin threshold that transfers across model families. (3) An assignment-level evaluation protocol over Codar-DNA-Bench regions that scores copy assignment, ambiguity calibration, and distinguishing-base recovery against alignment-derived ground truth.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Codar-DNA-Bench copy-localization and tandem-repeat items | Controlled sparse distinguishing bases and repeat arrays |
| Dataset | Additional repeat/paralog resources: a tandem-repeat expansion benchmark and a segmental-duplication variant set | Tests transfer beyond a single benchmark |
| Primary metric | Copy-assignment accuracy with ambiguity-aware scoring: correct assignment = 1, correct refusal on non-identifiable item = 1, forced wrong = 0, refusal on identifiable item = 0 | Penalizes forced wrong labels and rewards valid refusals |
| Secondary metric | Precision/recall of `D*` vs. alignment-derived distinguishing positions | Audits the returned distinguishing-base set |
| Baseline | Locus-level likelihood ranking | Tests whether ranking alone suffices |
| Baseline | Nearest-neighbor copy matching | Tests whether similarity matching suffices |
| Baseline | Fixed-decoder DNA-LM scoring | Tests whether our identifiability rule adds value |
| Baseline | Bayesian posterior-over-copies (marginalizing copy identity under a prior over repeat-array length/composition) | Tests whether refusal is just the low-posterior tail |
| Ablation-of-ours | CRVA without joint identifiability gate | Isolates the load-bearing condition |
| Ablation-of-ours | CRVA with median-`tau` instead of empirical-null `tau` | Isolates the calibration repair |
| Calibration diagnostic | Plot `m_ij` vs. alignment-derived divergence at distinguishing bases across model families | Tests margin monotonicity assumption |
| Calibration diagnostic | Controlled copy pairs sharing composition and length but differing in interruption order | Quantifies signature collapse |

### Why this setup validates the claim

The central claim is that copy assignment becomes reliable only when structural separation and the model's sparse-base evidence are jointly required, and that refusal is preferable to forced labels. Codar-DNA-Bench is the right dataset because its items are built from homologous and repetitive regions where distinguishing bases are few and repeat-array composition and length vary independently; this is exactly the regime where locus-level ranking and similarity matching should fail. Locus-level likelihood ranking tests the sub-claim that ranking copies by locus score is insufficient; nearest-neighbor matching tests that sequence similarity alone cannot resolve copies sharing composition and length; fixed-decoder scoring tests whether the model's per-base evidence is used correctly. The Bayesian posterior-over-copies baseline tests whether CRVA's refusal set is simply the low-posterior tail; if it is, the contribution is reframed as a calibrated abstention rule. The ablation removes the joint identifiability gate, so any gain attributable to the gate itself is separated from the gain attributable to the margin computation; the median-`tau` ablation isolates the empirical-null calibration repair. The ambiguity-aware accuracy metric is the right detector because it rewards correct assignments and correct refusals while penalizing forced wrong labels, which is precisely the failure mode the method is designed to avoid. The two calibration diagnostics empirically validate the linking assumptions before the main experiment: margin monotonicity and composition-length sufficiency. Transfer to two additional repeat/paralog resources establishes the rule as a general benchmark primitive rather than a single-dataset fix, and the correlation between `AMBIGUOUS` rate and known alignment ambiguity tests that claim.

### Expected outcome and causal chain

**vs. Locus-level likelihood ranking** — On a case where two paralog copies share repeat-array length and composition but differ at a few sparse bases, locus-level ranking produces a confident but wrong copy label because the locus score is dominated by shared sequence and cannot localize the variant. Our method instead computes pairwise margins at the distinguishing bases and refuses assignment when the margin falls below the empirical-null threshold, so we expect a noticeable gap on sparse-base items and parity on items with large structural separation.

**vs. Nearest-neighbor copy matching** — On a case where two copies have identical composition and length but differ in interruption order, nearest-neighbor matching collapses the signature and assigns the variant to the wrong copy because similarity cannot see the ordering difference. Our method instead represents each copy as a joint composition-and-length signature and tests identifiability before assigning, so we expect fewer forced errors on interruption-order items and more explicit `AMBIGUOUS` outputs where the signature is genuinely collapsed.

**vs. Fixed-decoder DNA-LM scoring** — On a case where the model is insensitive to single-base differences, fixed-decoder scoring produces a high-confidence assignment because it never checks whether the model's evidence actually separates the copies. Our method instead requires the structural test to pass and the pairwise margin to exceed the empirical-null threshold, and returns `AMBIGUOUS` with the failing pair when it does not, so we expect our method to convert these false assignments into refusals and to show a clear advantage on model-insensitivity items.

**vs. Bayesian posterior-over-copies** — On a case where the posterior is diffuse because the prior over repeat-array length/composition is broad, the Bayesian baseline assigns the maximum-posterior copy with low confidence but no refusal. Our method instead returns `AMBIGUOUS` when the structural or margin condition fails, so we expect CRVA's refusal set to differ from the low-posterior tail; if the two coincide, we reframe the contribution as a calibrated abstention rule and report the identifiability certificate as the distinguishing output.

### What would falsify this idea

If CRVA's gain over the baselines is uniform across all subsets rather than concentrated on sparse-base, interruption-order, and model-insensitivity items, or if the ablation without the joint identifiability gate matches CRVA's accuracy, then the central claim that joint identifiability is the load-bearing mechanism is wrong. If the calibration diagnostics show `m_ij` is not monotone in alignment-derived divergence or that the composition-length signature collapses on interruption-order pairs, the linking assumptions are falsified and the gate must be bounded accordingly.

## References

1. Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome
