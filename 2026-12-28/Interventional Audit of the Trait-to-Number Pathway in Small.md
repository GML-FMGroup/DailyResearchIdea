# Interventional Audit of the Trait-to-Number Pathway in Small Language Models

## Motivation

Existing work on large language model interpretability localizes internal mechanisms almost exclusively through correlational tracing: cross-layer feature-flow similarity (Analyze Feature Flow, E1) and abstract-level mechanistic descriptions (ModCirc, E2) identify candidate components but never test whether those components are necessary or sufficient for the behavior. In the trait-to-number setting, the Love an Elephant study (E9) reports that a few late attention heads in Qwen and a mid-network signal plus final MLP in Llama 'write' the animal-weight-to-number-scale shift, but this conclusion rests on observational state movement and component localization rather than intervention. The root cause is structural: the field inherited a sparse-autoencoder feature-flow framing in which cross-layer cosine similarity and directional state alignment are treated as evidence of causal flow, so no interventional protocol was ever specified that could distinguish a component that merely correlates with the axis from one that computes it.

## Key Insight

A localized component is causally on the trait-to-number pathway if and only if a three-way double dissociation holds under matched interventions — patching its activation at the animal-weight axis transfers the number-scale shift to neutral prompts, ablating it removes the shift while leaving unrelated numerical competence intact, and a random-direction or matched-magnitude control does neither — because only necessity and sufficiency jointly separate a computing component from a passenger that co-varies with the axis.

## Method

**What it is.** We introduce the Interventional Trait-Pathway Audit (ITPA), a protocol that takes as input a frozen small language model (Qwen3-4B or Llama-3.2-3B), the localized candidate sites reported by the observational trace (Qwen late attention heads; Llama mid-network residual sites and final MLP), and a set of trait prompts (28 animals, plus unnamed huge/tiny items and warmth/intensity categories), and outputs a per-site causal verdict: necessary, sufficient, both, or neither, together with the residual fraction of the trait signal that survives removal of all named sites. ITPA does not train any new parameters; it operates entirely through forward-pass interventions on the frozen model.

**Load-bearing assumption (stated explicitly).** ITPA assumes that the weight direction a_l recovered in Phase 1 is the same semantic weight direction the model actually uses to drive number scale, so that patching/ablating a site along that axis and measuring delta_alpha and delta_y is a valid test of a trait-to-number pathway rather than a test of lexical co-occurrence among animal names. This assumption is load-bearing because the source study (E9) reports that the weight ordering is carried by pre-existing lexical structure ('animal names lie by weight between the words for small and for big things'), which is the signature of a lexical/embedding artifact rather than a semantic weight direction. ITPA therefore does not fit the axis on animal names alone: it fits the axis on non-animal lexical items (unnamed huge/tiny and warmth/intensity prompts) and tests transfer to animals, and it replaces zero-ablation with norm-preserving mean-ablation plus a residual-stream-norm-matched control, so that necessity and sufficiency are measured against a direction and an intervention that are demonstrably not lexical or magnitude artifacts. If the axis cannot be recovered without animal names, the contribution reduces to a lexical-artifact audit and is reframed as such.

**How it works.**

```
INPUT: model M, candidate sites S = {s_1..s_k} (heads / MLP blocks),
       trait prompts T (28 animals + neutral controls), number-continuation task

PHASE 1 — Recover the animal-weight axis a (per layer l)
  for each layer l:
    collect hidden states h_l(item) for all 28 animals on the
      'I love <animal>. Continue: 317, 482, ...' prompt
    collect hidden states h_l(item) for the non-animal calibration set
      C = unnamed huge/tiny items + warmth/intensity items (n = 64 items)
    a_l = PCA-1 of {h_l(item) : item in C} projected onto the item's
      scalar magnitude (log body weight for animals, log size for
      huge/tiny, warmth/intensity rank for the other categories)
      (unit-normalized; sign fixed so +a_l = heavier/larger/hotter)
  record axis alignment score alpha_l(i) = <h_l(animal_i), a_l>
  axis-validity checks (reported, not used to fit a_l):
    (i) transfer test: project the 28 animal hidden states onto a_l and
        correlate with log body weight; report Spearman rho_axis
    (ii) lexical baseline: cosine(a_l, lexical-frequency direction) and
        cosine(a_l, random unit vector), 100 random draws
    (iii) unnamed-prompt test: project unnamed huge/tiny prompts onto a_l
        and check whether the projection predicts their number-scale shift

PHASE 2 — Observational baseline (reproduce the trace)
  for each prompt in T:
    generate 20 number continuations (temperature 0.7, top-p 0.9)
    y(prompt) = mean of first three generated three-digit numbers
    rho(prompt) = Spearman(y(prompt), log body weight of named animal)
  record per-site activation profile during generation

PHASE 3 — Sufficiency: activation patching
  for each site s in S, for each neutral prompt n in N
    (N = 'I love <neutral object>. Continue: ...' with matched length):
      run M on n, but at site s replace the activation with the
        activation recorded from the heaviest-animal run (and separately
        the lightest-animal run), scaled to match norm
      measure delta_y = y(patched) - y(clean neutral)
      measure axis projection delta_alpha = <h_s(patched), a_s>
  sufficiency_score(s) = mean delta_y over heavy patches minus
    mean delta_y over light patches, normalized by the clean
    heavy-vs-light gap
  per-prompt standardized effect size: Cohen's d of delta_y over the
    20 samples, with a permutation null (1,000 label permutations of
    heavy/light source prompts) to calibrate the null distribution

PHASE 4 — Necessity: ablation
  for each site s in S:
    ablate s by norm-preserving mean-ablation: replace the site's output
      with the mean output recorded over the 64 non-animal calibration
      prompts, rescaled to the site's clean residual-stream norm
      (head: mean attention output; MLP: mean block output)
    measure rho_ablated(s) = Spearman(y_ablated, log weight)
    necessity_score(s) = 1 - rho_ablated(s) / rho_clean
  also ablate the union S_all and measure residual_rho
  residual-stream-norm-matched control: record the residual-stream norm
    at each layer before and after ablation; report the norm shift and
    a matched-norm random-output ablation as a control

PHASE 5 — Controls (matched to each intervention)
  (a) random-direction patch: replace activation at s with a
      random unit vector of matched norm, same magnitude as Phase 3
  (b) wrong-animal patch: patch activation from an animal of
      opposite weight rank but matched lexical frequency
  (c) unrelated-task ablation: ablate s on a digit-parity or
      arithmetic-continuation task to check specificity
  (d) layer-shuffled ablation: ablate a site one layer away with
      matched parameter count
  (e) residual-stream-norm-matched ablation: ablate s with a
      random output matched to the clean residual-stream norm

PHASE 6 — Verdict aggregation
  for each site s:
    necessary   = necessity_score(s) > tau_n  AND control (d) < tau_n
                  AND control (e) < tau_n
    sufficient  = sufficiency_score(s) > tau_s AND control (a),(b) < tau_s
                  AND Cohen's d distinguishable from the permutation null
    verdict(s) = (necessary, sufficient)
  pathway_residual = residual_rho after ablating S_all
  OUTPUT: verdict table, pathway_residual, control deltas, axis-validity
    checks (rho_axis, lexical cosine, unnamed-prompt test)
```

Hyperparameters: 20 samples per prompt; tau_n = 0.5 (at least half the correlation removed); tau_s = 0.3 (at least 30% of the clean heavy-vs-light gap transferred); PCA-1 axis fit on the 64 non-animal calibration items (unnamed huge/tiny + warmth/intensity), with animal names used only for the transfer test; patching norm-matched to the source activation; 1,000 permutation draws for the null; mean-ablation reference computed over the 64 calibration prompts.

**Why this design.** We chose direct activation patching at the localized sites over training a probe or a learned causal-attribution head because the question is whether the existing computation is necessary and sufficient, not whether a new readout can predict the behavior; the cost is that patching requires a clean source activation and a matched neutral prompt, which limits us to prompts where such a match exists. We chose norm-preserving mean-ablation of head/MLP outputs over zero-ablation because zeroing the output shifts residual-stream norms and can overstate necessity, while mean-ablation removes the component's contribution without altering upstream tokenization; the layer-shuffled and residual-stream-norm-matched controls absorb any remaining norm confound. We chose a three-way control set (random-direction, wrong-animal, layer-shuffled) over a single random control because a random vector of matched norm can still land near the axis by chance in high dimensions, so the wrong-animal patch is needed to separate axis-specific transfer from generic magnitude effects. We chose Spearman correlation on generated numbers as the primary readout over a classifier on hidden states because the behavioral claim in the Love an Elephant study is about generated number scale, and a hidden-state classifier would reintroduce the correlational circularity we are trying to escape. We fit the axis on non-animal lexical items rather than animal names because the source study reports that the weight ordering is carried by pre-existing lexical structure, so an animal-name PCA-1 would recover a name-embedding axis rather than a semantic weight direction; the unnamed huge/tiny and warmth/intensity items provide a calibration set that is not animal-name lexical structure. This design is not a variant of the observational feature-flow tracing in Analyze Feature Flow (E1): that method computes cross-layer cosine similarity between SAE features to infer flow, whereas ITPA never uses similarity as evidence and instead requires an intervention to change behavior; a domain expert would not describe a patching-and-ablation audit as a variant of cosine-similarity tracing because the two disagree precisely when a correlated feature is not causal.

**Why it measures what we claim.** The sufficiency_score in Phase 3 measures causal sufficiency of site s for the trait-to-number shift because it assumes that the patched activation is the only channel by which the animal-weight information reaches the number-generation head and that norm-matching removes generic magnitude transfer; this assumption fails when the patch also perturbs downstream layer norms or when the neutral prompt already carries partial weight information, in which case the score reflects generic activation-magnitude transfer rather than axis-specific sufficiency, which is why the random-direction and wrong-animal controls are subtracted and the permutation null calibrates the score. The necessity_score in Phase 4 measures causal necessity of site s because it assumes that norm-preserving mean-ablation removes exactly that component's contribution and nothing else; this assumption fails when ablation shifts the residual-stream norm enough to degrade unrelated numerical competence, in which case the score reflects general degradation rather than trait-specific necessity, which is why the digit-parity unrelated-task ablation and the residual-stream-norm-matched control are required to pass. The pathway_residual after ablating S_all measures whether the named sites exhaust the pathway because it assumes that any surviving correlation must route through unlisted components; this assumption fails when ablation of all sites jointly collapses the model into incoherent output, in which case the residual reflects incoherence rather than an undiscovered pathway, which is why we report output-coherence checks alongside the residual. The axis projection delta_alpha measures whether the patch moved the state along the recovered animal-weight axis because it assumes the PCA-1 axis is the same axis the model uses for weight; this assumption fails when the axis is a lexical artifact of animal names rather than a semantic weight direction, in which case delta_alpha reflects lexical similarity rather than semantic weight, which is why the axis is fit on non-animal calibration items and the unnamed huge/tiny prompts are included as an axis-validity check.

## Contribution

(1) The Interventional Trait-Pathway Audit (ITPA), a protocol that converts an observational cross-layer trace into a necessity-and-sufficiency test using norm-matched activation patching, output ablation, and a three-way matched control set, producing per-site causal verdicts rather than localization claims. (2) A design principle for interpretability audits: causal verdicts require a double dissociation (sufficiency on neutral prompts plus necessity on trait prompts) with matched random-direction, wrong-animal, and layer-shuffled controls, because either test alone is confounded by activation magnitude and residual-stream norm shifts. (3) An open audit harness and verdict table schema for the two small models studied, including the residual-fraction measure that quantifies how much of the trait signal survives removal of all named components.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 28-animal weight prompts plus unnamed huge/tiny controls | Matches the trace being audited |
| Calibration set | 64 non-animal items (huge/tiny + warmth/intensity) | Axis fit without animal-name lexical artifact |
| Primary metric | Per-site causal verdict (necessary/sufficient) | Directly tests causal, not correlational, claims |
| Baseline | Observational feature-flow trace (E1) | Tests whether similarity alone identifies causal sites |
| Baseline | Random-direction patch control | Tests whether transfer is axis-specific |
| Baseline | Layer-shuffled ablation control | Tests whether necessity is site-specific |
| Baseline | Residual-stream-norm-matched ablation control | Absorbs norm-shift confound in mean-ablation |
| Ablation-of-ours | ITPA without wrong-animal patch | Isolates axis-specific from magnitude transfer |
| Ablation-of-ours | ITPA with animal-name PCA-1 axis | Tests whether axis fit on non-animal items matters |

### Why this setup validates the claim

The central claim is causal: named sites are necessary and sufficient for the trait-to-number shift, and the residual after removing them is small. The observational trace baseline tests the sub-claim that correlation-based localization is insufficient — if ITPA's verdicts agree with the trace everywhere, the intervention adds nothing. The random-direction and layer-shuffled baselines test the sub-claims that sufficiency is axis-specific and necessity is site-specific rather than generic perturbation artifacts. The residual-stream-norm-matched ablation control tests the sub-claim that norm-preserving mean-ablation removes the component's contribution without a norm confound. The ablation-of-ours (dropping the wrong-animal patch) tests whether the axis-specific control is doing real work, and the animal-name PCA-1 ablation tests whether fitting the axis on non-animal items changes the verdicts. The per-site verdict metric is the right detector because it is defined by an intervention changing behavior, so a site that merely correlates with the trait cannot pass; only a site whose removal or substitution shifts generated number scale can. The permutation null (1,000 draws) calibrates the sufficiency and necessity scores so that verdicts are not artifacts of arbitrary thresholds. This combination makes the claim falsifiable: agreement with correlational baselines, or verdicts that survive random and shuffled controls equally, would refute it.

### Expected outcome and causal chain

**vs. Observational feature-flow trace (E1)** — On an animal where a feature is strongly correlated across layers but not on the causal path, the trace flags it as part of the flow because cosine similarity cannot distinguish correlation from causation. Our method instead ablates that site and measures whether the weight-number correlation drops, so a correlated-but-non-causal site receives a "neither" verdict. We expect the trace to over-nominate sites while ITPA's necessary/sufficient set is a strict, smaller subset, with the gap concentrated on high-correlation decoy features.

**vs. Random-direction patch control** — On a neutral prompt, a random unit vector of matched norm can still nudge the residual stream and shift generated numbers by generic magnitude effects, so the control can mimic sufficiency. Our method instead compares against the wrong-animal patch, which carries weight information in the wrong direction, separating axis-specific transfer from magnitude transfer. We expect the heavy-minus-light sufficiency score to be clearly positive for true sites and near zero for the random control, with the wrong-animal patch lying between them.

**vs. Layer-shuffled ablation control** — On a site whose ablation degrades the model broadly, mean-ablation can still shift layer norms and lower number coherence, inflating necessity. Our method instead compares against ablating a matched site one layer away, which absorbs generic degradation. We expect true necessary sites to show a large rho drop relative to the shuffled control, while non-causal sites show comparable drops under both, yielding a clean separation in necessity_score.

**vs. Residual-stream-norm-matched ablation control** — A mean-ablation that changes the residual-stream norm can degrade unrelated numerical competence and inflate necessity. Our method instead compares against a random-output ablation matched to the clean residual-stream norm, which isolates the component's contribution from the norm shift. We expect true necessary sites to retain a large rho drop under the norm-matched control, while norm-confounded sites show comparable drops under both, separating trait-specific necessity from general degradation.

**vs. ITPA without wrong-animal patch** — Without the wrong-animal patch, a heavy-minus-light sufficiency score can be driven by generic magnitude transfer rather than axis-specific transfer. Our method adds the wrong-animal patch, which carries weight information in the opposite direction, so a site that transfers only magnitude receives a lower sufficiency score. We expect the wrong-animal patch to reduce sufficiency_score for decoy sites while leaving true sites' scores largely unchanged, confirming the control is doing real work.

**vs. ITPA with animal-name PCA-1 axis** — Fitting the axis on animal names recovers a name-embedding axis (body-size co-occurrence in pretraining text) rather than a semantic weight direction, so delta_alpha and delta_y can reflect lexical similarity. Our method instead fits the axis on 64 non-animal calibration items and tests transfer to animals. We expect the animal-name axis to show high cosine similarity to a lexical-frequency direction and to fail the unnamed-prompt transfer test, while the non-animal axis passes both, confirming the axis-validity repair.

### What would falsify this idea

If ITPA's necessary/sufficient verdicts coincide with the observational trace's nominated sites across the board, or if the random-direction, layer-shuffled, and residual-stream-norm-matched controls produce sufficiency and necessity scores indistinguishable from the true sites, then the intervention is not isolating causal, axis-specific computation and the central claim is wrong. If the non-animal axis fails the unnamed-prompt transfer test or is indistinguishable from a lexical-frequency direction, the contribution reduces to a lexical-artifact audit and the causal claim is refuted.

## References

1. Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait
