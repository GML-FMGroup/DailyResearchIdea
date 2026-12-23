# Generator-Invariant Decision Boundaries for Speech Deepfake Detection via Minimax Domain-Adversarial Training

## Motivation

Speech deepfake detectors such as AASIST4 achieve strong pooled EER on fixed benchmarks but degrade sharply on unseen generator families, languages, and channels; the abstract explicitly identifies unseen generator families as a remaining hard case. The structural root cause is that the decision boundary is optimized for average risk over the training mixture, so the W2V-BERT 2.0 / AASIST4 discriminative subspace is free to encode generator-family identity as a shortcut whenever that identity correlates with real/fake labels in the 42-corpus mixture. This is the same failure pattern documented across the field: ILLUSION reports limited generalization to zero-day attacks and performance degradation in multilingual and multi-modal contexts (E8), while FreqDebias shows detectors over-rely on specific frequency bands that do not transfer to unseen forgeries (E10).

## Key Insight

A decision boundary that is simultaneously optimal for real/fake discrimination and adversarially uninformative about generator-family identity, optimized under a worst-generator-family risk objective rather than pooled average risk, cannot use generator-family shortcuts and therefore must rely on cues that persist across generator families.

## Method

## GIDB: Generator-Invariant Decision Boundary

**(A) What it is.** GIDB is a training objective and lightweight head configuration for the AASIST4 architecture. It takes a W2V-BERT 2.0 embedding $z \in \mathbb{R}^{d}$ and the AASIST4 graph back-end representation $h \in \mathbb{R}^{d_h}$, and outputs a real/fake logit $s$ plus a generator-family logit vector $g \in \mathbb{R}^{K}$ used only during training. The trained artifact at inference is unchanged AASIST4 plus the invariance-regularized boundary; the generator head is discarded.

**Load-bearing assumption (stated explicitly).** GIDB assumes that generator-family identity is linearly/MLP-recoverable from the AASIST4 back-end representation $h$ and is separable from the real/fake discriminative direction, so that a gradient-reversal family classifier can strip family-identifiable directions from $h$ while leaving a family-invariant real/fake boundary intact. This assumption is verified, not assumed, by the calibration procedure in step 6 below: a post-hoc probe on frozen $h$ measures family-identifiability directly, and the adversarial weight $\alpha$ is gated per family by the measured real/fake–family mutual information so that the minimax does not fight an unremovable confound.

**(B) How it works.**

```pseudocode
Input: 42-corpus mixture D = {(x, y_real_fake, c_generator_family, corpus_id)}
       W2V-BERT 2.0 front-end F, scaled AASIST graph back-end B
       generator-family classifier G (2-layer MLP, hidden 256, GeLU)
       gradient-reversal layer R_lambda with lambda ramped 0 -> 0.1 over first 20% steps
       episodic sampler: each episode draws M=8 generator families, N=64 utterances/family
       family-label source: generator ID where available; corpus ID used as family proxy
       when generator ID is absent (recorded per family as label_type in {gen_id, corpus_proxy})

for each training step:
    # 1. Standard AASIST4 forward pass
    z = F(x)                      # W2V-BERT 2.0 embedding
    h = B(z)                      # scaled AASIST graph representation
    s = W_cls h + b_cls           # real/fake logit

    # 2. Generator-adversarial invariance head on the SAME embedding
    g = G(R_lambda(h))            # gradient reversal: G minimizes CE, B maximizes it

    # 3. Per-family losses on the episode
    for each family m in episode:
        L_cls[m] = BCE(s, y_real_fake) averaged over family m
        L_gen[m] = CE(g, c_generator_family) averaged over family m

    # 4. Invariant-risk minimization: worst-family emphasis, not pooled average
    w[m] = softmax( (L_cls[m] + beta * L_gen[m]) / tau )   # tau = 0.5, beta = 0.3
    L_IRM = sum_m w[m] * (L_cls[m] + beta * L_gen[m])

    # 5. Total objective
    L = L_IRM + alpha * mean_m L_gen[m]     # alpha = 0.1, adversarial term
    update F, B, W_cls to minimize L
    update G to minimize mean_m L_gen[m]    # via gradient reversal, B sees -alpha grad

    # 6. Per-family alpha gating (calibration, run every 500 steps on a held-out
    #    generator-ID-verified subset of 2,000 utterances; 512 per family where available)
    #    - freeze h, train a 2-layer MLP probe (hidden 256) to predict c_generator_family
    #    - measure probe accuracy A_probe[m] and real/fake-family mutual information I_m
    #    - set alpha_m = alpha * (1 - I_m / H(y_real_fake)) clipped to [0, alpha]
    #    - families with label_type == corpus_proxy are down-weighted: alpha_m *= 0.5
    #    - report L_gen separately for gen_id vs corpus_proxy families in logs

return F, B, W_cls   # G discarded at inference
```

Hyperparameters: $M=8$ families/episode, $N=64$ utterances/family, $\tau=0.5$, $\beta=0.3$, $\alpha=0.1$, gradient-reversal ramp $0\to0.1$ over first 20% of steps, probe calibration every 500 steps on 2,000 held-out utterances (512/family where available), probe MLP hidden 256 with GeLU. Family labels come from the 42-corpus metadata (corpus + generator ID where available; corpus ID used as family proxy when generator ID is absent), and each family is tagged with `label_type` so that $L_{gen}$ is reported separately for generator-ID-verified and corpus-proxy families.

**(C) Why this design.** We chose a gradient-reversal generator classifier on the AASIST4 back-end representation over post-hoc feature whitening or a separate disentanglement autoencoder because the invariance must be enforced on the same subspace that produces the real/fake logit; a separate encoder would leave the classifier free to re-encode generator identity, accepting the cost that adversarial training is less stable and requires the lambda ramp. We chose generator-stratified episodic sampling with a softmax worst-family weighting over standard pooled mini-batches because pooled EER is dominated by the largest corpora and cannot express worst-generator-family risk, accepting the cost of higher gradient variance per step and the need for a temperature $\tau$ to keep weights from collapsing onto one family. We chose a single shared representation $h$ for both heads over two separate branches because the invariance constraint is only meaningful if it binds the discriminative subspace itself, accepting the cost that the generator head can partially degrade real/fake accuracy if $\alpha$ is too large; the per-family $\alpha$ gating in step 6 is the concrete guard against that cost, dropping the adversarial weight on families where real/fake and family are near-perfectly confounded. This is not a variant of the domain-adversarial neural network (DANN) recipe: DANN targets domain shift between a source and a target domain with a single domain label, whereas GIDB operates over many generator families inside one training mixture, couples the adversarial signal to a worst-family risk weighting rather than a pooled domain loss, and places the invariance head on the AASIST4 graph back-end rather than on an image feature extractor; a domain expert would not describe it as DANN because the load-bearing mechanism is the interaction between the minimax family-classifier term and the invariant-risk weighting, not the gradient reversal alone.

**(D) Why it measures what we claim.** The generator-family cross-entropy $L_{gen}[m]$ measures generator-family identifiability of the discriminative subspace because the gradient-reversal layer makes the back-end minimize the negative of the generator head's loss, so a low $L_{gen}$ after convergence indicates that $h$ has been pushed toward a representation from which family identity is hard to recover; this assumption fails when generator-family labels are noisy or when a family is represented by a single corpus with idiosyncratic channel effects, in which case $L_{gen}$ reflects corpus/channel identity rather than generative-family identity — which is why step 6 reports $L_{gen}$ separately for `gen_id` and `corpus_proxy` families and why the post-hoc probe accuracy $A_{probe}[m]$ on frozen $h$ is the direct operationalization of family-identifiability rather than the adversarial head's training loss alone. The worst-family softmax weight $w[m]$ measures worst-generator-family risk because the softmax over per-family losses upweights families with high combined loss, so $L_{IRM}$ approximates a soft maximum over families; this assumption fails when the episode contains fewer families than the full mixture or when $\tau$ is large, in which case $w$ reverts toward uniform weighting and $L_{IRM}$ reflects pooled average risk instead. The invariance-regularized boundary $s$ measures generator-invariant real/fake discrimination because the joint objective penalizes family-identifiable directions in $h$ while preserving BCE on $y$, so the surviving directions must separate real from fake without separating families; this assumption fails when real/fake and generator-family are perfectly confounded in the training mixture (e.g., all fakes from one family), in which case the adversarial term cannot remove the shortcut without destroying the label signal and the boundary reflects the confound instead — the per-family $\alpha_m$ gate in step 6 detects this case via the measured mutual information $I_m$ and reduces the adversarial weight on the confounded family rather than letting the minimax fight an unremovable signal.

## Contribution

(1) A generator-invariant decision-boundary training objective for speech deepfake detection that couples a gradient-reversal generator-family classifier on the AASIST4 back-end representation with a worst-generator-family invariant-risk weighting over generator-stratified episodes. (2) A design principle showing that worst-family risk weighting, not pooled EER, is the correct training signal for cross-generator generalization, and that the invariance head must sit on the same representation that produces the real/fake logit. (3) A reproducible training protocol over the 42-corpus mixture with family-stratified episodic sampling and a ramped adversarial schedule.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | AASIST4 42-corpus mixture + 20 test sets | Multi-family training, unseen-generator evaluation |
| Primary metric | Pooled EER | Directly comparable to AASIST4 baseline |
| Secondary metric | Per-generator-family EER curves | Shows scaling on unseen families, not one pooled number |
| Diagnostic metric | Post-hoc family-probe accuracy on frozen $h$ | Operationalizes family-identifiability of $h$ |
| Baseline | AASIST4 | Tests whether invariance adds beyond scale |
| Baseline | FreqDebias | Tests spectral-bias alternative mechanism |
| Baseline | F-SAT | Tests robust-training alternative mechanism |
| Baseline | Vanilla DANN (single pooled domain label) | Isolates multi-family minimax from single-domain adversarial |
| Baseline | Group-DRO without gradient reversal | Isolates worst-family weighting from invariance term |
| Ablation-of-ours | GIDB without gradient reversal | Isolates adversarial invariance term |
| Ablation-of-ours | GIDB with $\alpha_m$ gating disabled | Isolates per-family confound gating |
| Ablation-of-ours | GIDB with corpus-proxy families only | Isolates generator-ID vs channel identity |
| Feasibility pilot | 5–10 corpus subset, 3 unseen-generator test sets, single 8-GPU node for one week | Direction-of-effect check before full 42-corpus run |

### Why this setup validates the claim

The central claim is that a generator-invariant decision boundary improves generalization to unseen generator families, not merely to the training mixture. AASIST4 establishes the strong same-architecture reference, so any gain from GIDB cannot be attributed to the W2V-BERT front-end, the scaled graph back-end, or the 42-corpus training data that AASIST4 already uses; it isolates the new objective. FreqDebias tests a competing mechanism—debiasing frequency reliance—so if GIDB's advantage is concentrated on unseen-generator test sets where frequency shortcuts differ, the invariance mechanism is doing work beyond spectral debiasing. F-SAT tests a robustness-oriented alternative and probes whether GIDB's gains are merely adversarial-robustness gains. Vanilla DANN with a single pooled domain label and Group-DRO without gradient reversal are the two formal controls that isolate the claimed novelty: only the interaction of the multi-family minimax classifier term with the worst-family weighting should yield the unseen-generator gain, and if either control matches GIDB the interaction claim is unsupported. The ablation without gradient reversal removes the adversarial term while keeping episodic worst-family weighting, so it separates the invariance constraint from the risk-weighting component; the $\alpha_m$-gating ablation and the corpus-proxy-only ablation test whether the invariance term is about generative family rather than channel identity. The post-hoc family-probe accuracy on frozen $h$ is the direct diagnostic that the gradient-reversal term actually removes family-identifiable directions, rather than inferring this from the adversarial head's training loss. Pooled EER across the 20 test sets is the right primary metric because it aggregates the unseen-generator, language, and channel shifts that the claim targets, and it is the metric on which AASIST4's 4.05% pooled EER is reported, making the comparison falsifiable rather than metric-dependent; per-generator-family EER curves are reported alongside it so that a pooled shift cannot hide a family-level regression.

### Expected outcome and causal chain

**vs. AASIST4** — On a test set from an unseen generator family whose channel and codec characteristics differ from the 42 training corpora, AASIST4 produces elevated EER because its back-end representation retains directions that encode generator-family identity, and those directions are spuriously correlated with the real/fake label in training. Our method instead suppresses family-identifiable directions in $h$ via the gradient-reversal generator head while preserving BCE on the real/fake label, so the surviving subspace must separate real from fake without separating families. We expect a noticeable pooled EER reduction concentrated on the unseen-generator and unseen-language test sets, with near-parity on the in-domain benchmarks where AASIST4 already sits below 1% EER, and a corresponding drop in post-hoc family-probe accuracy on frozen $h$ for GIDB relative to AASIST4.

**vs. FreqDebias** — On a cross-domain test set where the forgery's frequency signature differs from training forgeries, FreqDebias produces degraded EER because its Fo-Mixup and consistency regularization diversify frequency characteristics but do not remove generator-family identity from the discriminative subspace; a novel generator can still be separated by non-frequency family cues. Our method instead binds the invariance constraint directly to the same representation $h$ that produces the real/fake logit, so family identity is penalized regardless of whether it lives in frequency or elsewhere. We expect GIDB to show a larger gap over FreqDebias specifically on unseen-generator subsets than on frequency-shifted subsets, indicating the mechanism is family-invariance rather than spectral debiasing.

**vs. F-SAT** — On corrupted or adversarially attacked audio, F-SAT produces lower accuracy because its frequency-selective adversarial training targets high-frequency perturbations but leaves generator-family shortcuts in the back-end representation intact. Our method instead combines the worst-family invariant-risk weighting with the adversarial generator head, so the boundary is pushed away from family-identifiable directions even under corruption. We expect GIDB to match F-SAT on clean and corrupted subsets while showing an additional gain on unseen-generator subsets, and the no-gradient-reversal ablation to lose most of that unseen-generator gain while retaining the worst-family weighting effect.

**vs. Vanilla DANN (single pooled domain label)** — Vanilla DANN applies gradient reversal against one pooled domain label, so it cannot express per-family worst-case risk and its adversarial signal is diluted across the 42-corpus mixture. We expect vanilla DANN to show a smaller unseen-generator gain than GIDB and a weaker drop in family-probe accuracy, with the gap between GIDB and vanilla DANN concentrated on the families that are rare in the mixture, indicating that the multi-family minimax and worst-family weighting—not gradient reversal alone—drive the effect.

**vs. Group-DRO without gradient reversal** — Group-DRO keeps the episodic worst-family weighting but has no adversarial family classifier, so family-identifiable directions in $h$ are never penalized. We expect Group-DRO to improve worst-family EER relative to AASIST4 but to leave post-hoc family-probe accuracy on $h$ near the AASIST4 level, and to show a smaller unseen-generator gain than GIDB; the residual gap between Group-DRO and GIDB is the portion attributable to the invariance term.

### What would falsify this idea

If GIDB's gain over AASIST4 is uniform across all subsets rather than concentrated on unseen-generator and unseen-language test sets, or if the no-gradient-reversal ablation matches the full method on those subsets, then the invariance mechanism is not what produces the improvement and the central claim is wrong. A second falsifying pattern is if the generator-family head's loss fails to decrease under gradient reversal while EER still improves, or if the post-hoc family-probe accuracy on frozen $h$ does not drop for GIDB relative to AASIST4, indicating the gain comes from episodic weighting rather than family invariance.

## References

1. AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks
