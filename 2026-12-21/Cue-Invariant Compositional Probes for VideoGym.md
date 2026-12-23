# Cue-Invariant Compositional Probes for VideoGym

## Motivation

VideoGym (Can Video Generation Models Really Learn to Reason?) verifies rendered frames frame by frame across seven generalization levels, yet its combined-rule failures show that separately mastered rules do not compose; because the verifier only inspects output frames, it cannot distinguish a generator that composes rule slots from one that retrieves a familiar task pattern indexed by surface prompt cues. This is a shared residual gap across evaluation-alignment work such as GRADEO and Video-Bench, which also score outputs without establishing compositional rule closure in the generator's task representation; the root cause is that no existing probe intervenes on surface phrasing while holding the underlying rule composition fixed, so retrieval and composition remain observationally equivalent.

## Key Insight

Holding the underlying rule composition fixed while varying surface phrasing and cue order makes retrieval-by-surface-cue and genuine rule composition produce different latent rule-slot readouts, so a paired invariance-and-closure test identifies compositional reasoning without relying on rendered output alone.

## Method

**What it is.** Cue-Invariant Compositional Probing (CICP) is a paired-intervention probe layered on VideoGym. Given a trained video generator and its task-conditioning interface, CICP takes a base rule composition (a set of VideoGym rules with an intended frame-level outcome) and emits matched prompt pairs that express the same composition under different surface phrasings and cue orders, then reads an intermediate rule-slot representation and the frame-level outcome for both members of each pair.

**Load-bearing assumption (stated explicitly).** CICP assumes that the generator's conditioning interface contains a linearly readable, additive rule-slot representation: that a linear probe fit on single-rule prompts recovers a slot vector for each rule, and that the readout for a multi-rule prompt is well-approximated by the composition of those single-rule slot vectors. If this assumption fails — because the probe is misspecified, because rules interact non-additively, or because the probe picks up surface-correlated directions the decoder ignores — then `Clos_c` and `Closure_gap_c` reflect probe misspecification or slot interference rather than failure to compose. The calibration and composition-operator steps below make this assumption testable per baseline rather than assumed.

**How it works.**

```pseudocode
# Phase 0: probe calibration (per baseline, before any closure claim)
input: single-rule prompts S = {(p_r, r)} for r in R, held-out split
for each baseline model m:
    fit linear probe W (d x |R|) on conditioning-interface activations h(p)
        of S_train (80% of single-rule prompts), logistic loss, L2 lambda=1e-2
    acc_m = top-1 rule classification accuracy on S_heldout (20%)
    r2_m  = held-out R^2 of W^T h(p) predicting one-hot rule indicator
    if acc_m <= chance + 0.05 (chance = 1/|R|):
        mark baseline m as NO_READABLE_RULE_REPRESENTATION
        exclude m from closure-gap comparisons; report acc_m, r2_m only

# Phase 1: paired prompt construction (per base composition c)
input: VideoGym rule set R, composition c = (r1,...,rk), template bank T
for each c:
    P_surf = {render(c, t) for t in T}          # >=4 phrasings, same rules
    P_order = {permute_cues(render(c, t)) for t in T}  # cue-order permutations
    P_neg  = {render(c_with_one_rule_dropped, t)}       # closure controls
    pair_set(c) = {(p, p') : p in P_surf, p' in P_order}

# Phase 2: latent readout
for each prompt p:
    h(p) = read_rule_slots(generator, p)   # d-dim rule-slot vector at the
                                           # conditioning interface, before decoding
    y(p) = VideoGym_frame_verifier(generate(p))  # frame-level outcome

# Phase 3: composition operator fit (data-driven, replaces fixed additive target)
for each baseline m (only if acc_m > chance + 0.05):
    fit composition function f_m: R^{k*d} -> R^d
        architecture: 2-layer MLP, hidden=256, GeLU, dropout=0.1
        training data: held-out compositions c with their h(p) readouts
        loss: MSE(h(p), f_m(h(r1),...,h(rk))), Adam lr=1e-3, 200 epochs
    report held-out composition residual R^2 of f_m

# Phase 4: invariance and closure statistics
Inv_c = mean over (p,p') of 1 - cos(h(p), h(p'))        # cue invariance
Clos_c = mean over p of ||h(p) - f_m(h(r1),...,h(rk))||  # closure to
                                                          # learned composition
OutInv_c = mean over (p,p') of 1[y(p) == y(p')]          # outcome invariance
Closure_gap_c = Clos_c - Clos_c_neg                       # composition vs
                                                          # dropped-rule control
```

Rule-slot readout is obtained by training a linear probe (logistic regression, L2 lambda=1e-2) on the generator's conditioning-interface activations using held-out compositions, then applying it to the paired prompts; `f_m` is the probe-predicted composition operator fit on held-out compositions from the same generator, evaluated on compositions. Hyperparameters: >=4 phrasings per composition, all cue-order permutations for k<=4 rules, 20% of compositions held out from probe fitting, 20% of single-rule prompts held out for calibration. A baseline whose probe cannot decode single rules above chance + 0.05 is reported as having no readable rule representation and is excluded from closure-gap comparisons rather than scored as maximal failure.

**Why this design.** We chose paired surface-phrasing and cue-order interventions over a single-prompt invariance score because a lone prompt cannot separate retrieval from composition, accepting the cost of a larger prompt suite and the need to control for phrasing difficulty. We chose a linear probe on the conditioning interface over end-to-end fine-tuning because the probe must not alter the generator being diagnosed, accepting that it measures only what is linearly readable at that interface. We chose closure-to-composed-slot distance over output-only frame accuracy because frame-level verification in VideoGym already shows combined-rule failure but cannot localize it to retrieval versus composition, accepting the assumption that rule slots are linearly accessible. We chose a learned composition operator `f_m` over a fixed additive sum because the load-bearing assumption of additivity is exactly what VideoGym's combined-rule failures call into question, accepting that `f_m` must be fit per baseline and its held-out residual R^2 reported. This is not a variant of GRADEO or Video-Bench: those train or prompt evaluator models to score rendered videos, whereas CICP intervenes on the generator's latent task representation and uses the frame verifier only as a secondary outcome check.

**Why it measures what we claim.** `Inv_c` measures prompt-cue invariance of the learned task representation because it compares rule-slot readouts across prompts that differ only in surface phrasing under the assumption that phrasing carries no rule content; this assumption fails when a phrasing inadvertently changes rule salience, in which case `Inv_c` reflects phrasing sensitivity rather than retrieval. `Clos_c` measures compositional rule closure because it compares the readout for a composed rule set against the output of the learned composition operator `f_m` under the assumption that `f_m` captures the generator's own slot composition; this assumption fails when rules interact non-additively in a way `f_m` cannot fit, in which case `Clos_c` reflects slot interference rather than failure to compose. `Closure_gap_c` measures whether closure is specific to valid compositions because it subtracts the dropped-rule control under the assumption that dropped-rule prompts are matched in difficulty; this assumption fails when dropped-rule prompts are systematically easier, in which case the gap reflects difficulty rather than composition. The calibration gate (probe accuracy and R^2 on held-out single-rule prompts) measures whether the linearly readable subspace is a usable task representation because it tests decoding above chance under the assumption that a rule-correlated direction exists; this assumption fails when the probe reads near-random vectors, in which case closure claims are withheld rather than reported as maximal failure.

## Contribution

(1) Cue-Invariant Compositional Probing (CICP), a paired-intervention probe that combines surface-phrasing and cue-order invariance with rule-slot closure checks on a video generator's conditioning interface. (2) A design principle showing that compositional rule closure in video generation must be diagnosed at the latent rule-slot level rather than through frame-level verification alone, because retrieval and composition are observationally equivalent in output space. (3) A paired prompt-pair construction protocol and closure-gap statistic that can be layered onto VideoGym's seven-level protocol without retraining the generator.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VideoGym held-out compositions (50 compositions, 20% held out from probe fitting) | Matched rule compositions with frame-level verifier |
| Primary metric | Closure gap (Clos_c − Clos_c_neg), gated on probe calibration | Separates composition failure from retrieval failure |
| Calibration metric | Probe top-1 rule accuracy and held-out R^2 on single-rule prompts | Gates closure claims on readable rule representation |
| Baseline | Post-trained VideoGym SFT model | Tests whether post-training alone fixes composition |
| Baseline | Post-trained VideoGym RLVR model | Tests whether RL post-training fixes composition |
| Baseline | Untrained base video generator | Tests whether reasoning exists before post-training |
| Ablation-of-ours | CICP without cue-order pairs | Tests whether paired interventions are necessary |
| Ablation-of-ours | CICP with fixed additive `compose_slots` instead of learned `f_m` | Tests whether learned composition operator is necessary |

### Why this setup validates the claim

The design asks a single falsifiable question: does the generator's conditioning interface carry a cue-invariant, composable rule representation, and does the absence of that representation explain the combined-rule failure VideoGym already reports? The calibration gate is the first line of defense: before any closure gap is interpreted, the linear probe must decode single rules above chance + 0.05 on held-out single-rule prompts, and the held-out R^2 of the learned composition operator `f_m` is reported. A baseline that fails calibration is reported as having no readable rule representation and excluded from closure-gap comparisons, so a near-random readout cannot masquerade as maximal compositional failure. The three baselines isolate the sub-claims. The untrained base generator tests whether any rule-slot structure exists before post-training; if its closure gap is already near zero and calibration passes, the probe is measuring nothing and the claim collapses. The SFT and RLVR models test whether the post-training regimes that improve familiar-task accuracy also produce closure; if they do, then combined-rule failure is not a representation problem and CICP's diagnostic value is void. The ablation without cue-order pairs tests whether the paired intervention, rather than a single-prompt readout, is what makes invariance measurable — if the ablation matches full CICP, the pairing is decorative. The additive-vs-learned composition ablation tests whether the load-bearing additivity assumption is doing the work; if the fixed additive target and the learned `f_m` produce the same closure gap, the learned operator is unnecessary. Closure gap is the right primary metric because it is the only quantity that separates "the rule was retrieved but not composed" from "the rule was never retrieved," which is exactly the distinction the method claims to localize; outcome invariance alone would be confounded by phrasing difficulty.

### Expected outcome and causal chain

**vs. Untrained base video generator** — On a held-out composition such as "object appears only after the light changes and then moves left," the base generator produces frames that satisfy neither rule reliably because its conditioning interface encodes surface scene descriptors rather than discrete rule slots, so the linear probe reads near-random vectors and the dropped-rule control is indistinguishable from the full composition. Our method instead fits the probe on single-rule prompts, where even a weak generator exposes some rule-correlated direction, and then measures whether the composed readout lands near the output of the learned composition operator `f_m`. We expect the base model to show a closure gap near zero with high Inv_c but low OutInv_c — invariance without composition — and, critically, to fail or barely pass the calibration gate (probe accuracy near chance + 0.05), in which case it is reported as having no readable rule representation rather than as a compositional failure.

**vs. Post-trained VideoGym SFT model** — On a composition combining two rules each mastered alone, the SFT model renders familiar task patterns and fails the combined frame verifier because post-training reinforces pattern retrieval rather than slot composition; its readout for the composition sits close to one constituent rule's slot vector, not the output of `f_m`. Our method detects this as a large Clos_c that does not shrink relative to the dropped-rule control, while Inv_c stays high because phrasing changes do not move the retrieved pattern. We expect SFT to pass calibration on single-rule prompts and show a substantial closure gap concentrated on combined-rule compositions but near-parity on single-rule prompts, matching the generalization boundary VideoGym reports.

**vs. Post-trained VideoGym RLVR model** — On an unseen combination of rules that were each reinforced during RLVR, the model still drops to near-zero frame accuracy because reward-driven post-training sharpens familiar task patterns without building a composable rule representation; the probe readout shows the same slot collapse as SFT. Our method instead reads the conditioning interface directly and shows that the closure gap persists even where outcome accuracy is high on trained tasks, localizing the failure to composition rather than rendering. We expect RLVR to narrow the gap on trained combinations but leave a clear residual gap on held-out combinations, with Inv_c remaining high throughout and calibration passing on single-rule prompts.

### What would falsify this idea

If the closure gap is uniformly near zero across all calibrated baselines and the cue-order ablation, then the conditioning interface already carries cue-invariant compositional structure and the claimed retrieval-versus-composition failure does not exist. If instead the gap appears equally on single-rule prompts and combined-rule prompts, the metric is tracking general prompt difficulty rather than composition, and the central claim is wrong. If the learned composition operator `f_m` and the fixed additive target produce identical closure gaps, the additivity assumption is not load-bearing and the learned operator adds nothing.

## References

1. Can Video Generation Models Really Learn to Reason?
