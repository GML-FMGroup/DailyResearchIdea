# Executor-Fidelity Calibration for Program Synthesis from Demonstrations

## Motivation

Existing synthesis systems treat the executor/renderer as a trusted deterministic oracle, so silent semantic errors—programs that compile and render plausibly only because the executor deviates from the intended specification—are invisible to the synthesis objective. In Inverse VFX (E3), every output is judged solely by rendering against checklists, and the executor is assumed faithful; transductive synthesis (E4) and syntax-tree diffusion (E2) similarly eliminate hypotheses using executor outputs without modeling executor infidelity. This shared assumption means no branch can detect when a synthesized program's correctness depends on an executor bug, engine version drift, or node-semantics mismatch.

## Key Insight

The executor's semantic gap is identifiable from the synthesis objective itself because disagreement between checklist-verified outputs and executor-rendered outputs on actively probed synthetic effect trees isolates executor error from program error, yielding a per-node fidelity estimate that can down-weight hypotheses whose plausibility is contingent on that error.

## Method

**What it is.** We introduce FIDEL (Fidelity-Informed Demonstration-Executor Learning), a synthesis loop that outputs an effect tree plus a per-node executor-fidelity score. Inputs: a text description, optional reference video frames, a grammar-constrained program prior (fine-tuned LLM as in Inverse VFX), and a black-box executor E. Outputs: a ranked set of candidate effect trees with calibration weights, and a node-level fidelity map.

**Load-bearing assumption (stated explicitly).** The per-node fidelity residual is a valid, node-localized estimate of executor infidelity only if two conditions hold: (i) the checklist for each node is complete enough that a correct render passes and an incorrect render fails, and (ii) the residual is measured by a controlled contrast that holds all other nodes fixed, so that the residual is not contaminated by node interactions or checklist ambiguity. We make this assumption explicit and calibrate against a measured judge noise floor so that residuals within noise are assigned zero fidelity weight.

**How it works.**

```pseudocode
# Phase 0: Judge noise-floor calibration
noise_samples = []
for i in range(30):
    tree = sample_synthetic_trees(grammar, n=1, depth<=4)[0]
    rendered = E.execute(tree)
    score = checklist_judge(rendered, tree.spec_checklist)
    noise_samples.append(score)
sigma_judge = std(noise_samples)  # per-node noise floor, e.g. 0.05

# Phase 1: Fidelity probing via controlled contrast
probe_set = sample_synthetic_trees(grammar, n=200, depth<=4)
fidelity = {node: [] for node in grammar.nodes}
for tree in probe_set:
    for node in tree.nodes:
        # paired contrast: same tree, node replaced by a reference variant
        tree_ref = tree.replace(node, reference_variant(node))
        rendered = E.execute(tree)
        rendered_ref = E.execute(tree_ref)
        score = checklist_judge(rendered, tree.spec_checklist)
        score_ref = checklist_judge(rendered_ref, tree.spec_checklist)
        residual = abs(score - score_ref)
        if residual > 2 * sigma_judge:  # only residuals exceeding judge noise
            fidelity[node].append(residual)
        else:
            fidelity[node].append(0.0)  # within noise -> zero fidelity weight
fidelity_map = {node: mean(residuals) for node, residuals in fidelity.items()}

# Phase 2: Calibrated synthesis
candidates = grammar_constrained_llm(description, frames, k=50)
for tree in candidates:
    rendered = E.execute(tree)
    raw_score = checklist_judge(rendered, description_checklist)
    # down-weight if tree's nodes have high fidelity residual
    node_fid = aggregate_fidelity(tree, fidelity_map)  # mean over nodes
    calibrated_score = raw_score * exp(-lambda * node_fid)  # lambda tuned on held-out split
ranked = sort(candidates, key=calibrated_score)
return ranked, fidelity_map
```

**Why this design.** We chose active probing of synthetic trees over passive calibration from the training corpus because passive data confounds executor error with program error, accepting the cost that probing requires executor access at synthesis time. We chose a per-node residual via controlled contrast (paired trees differing only in the target node) over a global scalar because silent errors are localized to specific grammar nodes, and marginal ablation residuals are contaminated by node interactions; the controlled contrast isolates the node's effect, accepting higher probe cost (two executor calls per node per tree). We chose exponential down-weighting over hard rejection because some high-fidelity-residual nodes are still correct, accepting that low-residual-but-wrong programs may survive. We calibrate lambda on a held-out split of 50 prompts rather than fixing it at 2.0, and we assign zero fidelity weight to nodes whose residual is within 2*sigma_judge of the judge noise floor. This differs from Inverse VFX (E3), which treats the executor as a trusted oracle and judges only rendered video against checklists; FIDEL explicitly models executor infidelity as a separate latent variable and uses it to rescore candidates, so an expert would not describe FIDEL as a variant of VFX-Bench evaluation.

**Why it measures what we claim.** The per-node fidelity residual measures executor semantic gap because the assumption is that the controlled contrast (paired trees differing only in the target node) isolates executor deviation from program intent, and that the checklist is complete enough per node that a correct render passes and an incorrect render fails; this assumption fails when the checklist itself is underspecified for a node or when the reference variant is not semantically neutral, in which case the residual reflects checklist ambiguity or reference-variant choice rather than executor error. The calibrated score measures program correctness under executor uncertainty because the assumption is that high-fidelity-residual nodes are the sole source of silent errors and that residuals above the judge noise floor are attributable to the executor; this fails when a low-residual node interacts with a high-residual node in a way that masks error, in which case the score reflects local fidelity rather than global correctness.

## Contribution

['A fidelity-calibration framework (FIDEL) that estimates per-node executor semantic gap via active probing of synthetic effect trees and integrates it as a multiplicative penalty into the synthesis ranking objective.', 'A design principle that executor infidelity is a separable latent variable from program error, enabling silent semantic errors to be detected from the synthesis objective alone without external ground-truth execution traces.', 'A node-level fidelity map artifact that can be reused across synthesis episodes and transferred across engine versions to diagnose executor drift.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VFX-Bench (Inverse VFX) | Executable effect trees with render-in-loop checklists |
| Primary metric | Checklist pass rate | Judges rendered output against per-prompt specifications |
| Baseline | Tree-writing LLM (Inverse VFX) | Trusts executor as oracle, no fidelity modeling |
| Baseline | Coding agent | Writes engine code without tree-level fidelity signal |
| Baseline | Retrieval-based VFX | Nearest tutorial reuse, no executor-error correction |
| Ablation-of-ours | FIDEL w/o per-node residual (global scalar) | Isolates value of node-level fidelity localization |
| Ablation-of-ours | FIDEL w/o judge noise-floor calibration | Tests whether noise-floor thresholding is necessary |
| Ablation-of-ours | FIDEL w/o controlled contrast (marginal ablation) | Tests whether paired contrast beats removal-based residual |

### Why this setup validates the claim

The central claim is that modeling executor infidelity as a separate latent variable and rescoring candidates by node-level fidelity improves synthesis under a silently-erroneous black-box executor. VFX-Bench is the right testbed because its checklist judge scores rendered video, so executor deviation directly corrupts the signal any tree-writing method relies on — exactly the regime FIDEL targets. The tree-writing LLM baseline (Inverse VFX) tests whether fidelity rescoring beats trusting the executor as an oracle; the coding agent tests whether grammar-constrained trees plus fidelity beat free-form code generation on the same silent-error interface; retrieval tests whether fidelity correction beats nearest-neighbor reuse. The ablation — collapsing per-node residuals into a global scalar — is the decisive control: if node-level localization is the mechanism, the ablation should lose most of the gain while the full method retains it. The additional ablations (no noise-floor calibration, marginal ablation instead of controlled contrast) test the two conditions of the load-bearing assumption: if removing noise-floor calibration or using marginal ablation does not hurt, then the assumption's repair is not doing the work we claim. Checklist pass rate is the correct primary metric because it is judged on rendered output, so a method that merely writes prettier trees without compensating for executor error cannot score higher; only genuine fidelity-aware rescoring converts into passes.

### Expected outcome and causal chain

**vs. Tree-writing LLM (Inverse VFX)** — On a case where a grammar node compiles to a subtly wrong native effect (silent error, e.g. a particle emission offset that renders plausibly but violates the checklist), the baseline produces a tree that scores well in its own head but fails the rendered checklist because it treats the executor as a trusted oracle and never attributes residual to the node. Our method instead down-weights candidates whose nodes sit in high-fidelity-residual regions via the calibrated exponential term, so we expect a noticeable gap on prompts whose correct trees route through high-residual nodes, and parity on prompts using only low-residual nodes.

**vs. Coding agent** — On a case where the agent writes engine code that compiles and renders but silently misses a specification clause (e.g. timing of an effect layer), the agent produces plausible-looking output with no per-node attribution because it operates on free-form code without a closed-vocabulary tree or fidelity map. Our method instead keeps generation inside the grammar so each node can be probed and scored, so we expect the agent to trail on multi-clause checklists where silent errors are localized, while both methods are comparable on single-clause prompts.

**vs. Retrieval-based VFX** — On a case where the nearest tutorial tree shares surface description but one node's executor behavior differs from the tutorial's rendered outcome, retrieval produces a near-miss tree because it has no mechanism to detect executor deviation at that node. Our method instead probes synthetic trees to localize the residual and rescales the retrieved candidate's score, so we expect retrieval to lose specifically on prompts whose nearest neighbor contains high-residual nodes, with near-equal performance on prompts whose neighbors are low-residual.

**vs. FIDEL w/o per-node residual (global scalar)** — On a case where a high-residual node is masked by a downstream low-residual node, the global scalar averages the residual across all nodes and dilutes the signal, so the ablation produces a calibrated score that is nearly identical to the raw score and fails to down-weight the masked candidate. Our method instead preserves the per-node residual and aggregates only over nodes whose residual exceeds the judge noise floor, so we expect the full method to retain most of the gain on prompts with localized silent errors while the global-scalar ablation loses it.

**vs. FIDEL w/o judge noise-floor calibration** — On a case where the checklist judge itself is noisy (e.g., repeated judging of identical renders yields scores varying by ±0.05), the ablation without noise-floor calibration treats judge variance as executor infidelity and assigns spurious residuals to low-error nodes, leading to over-penalization of correct candidates. Our method instead thresholds residuals at 2*sigma_judge, so we expect the full method to outperform the ablation on prompts where judge noise is high, with parity on prompts where judge noise is low.

**vs. FIDEL w/o controlled contrast (marginal ablation)** — On a case where a node's error is masked by a downstream node, the marginal ablation (removing the node) yields near-zero residual because the downstream node compensates, so the ablation fails to flag the node as high-fidelity-residual. Our method instead uses paired trees differing only in the target node, which isolates the node's effect and reveals the residual, so we expect the full method to detect more high-residual nodes and achieve higher checklist pass rate on prompts involving masked errors.

### What would falsify this idea

If the fidelity-calibrated ranking produces a uniform gain across high-residual and low-residual subsets rather than a gain concentrated where the predicted executor-error failure mode occurs, the central claim that per-node fidelity modeling is the causal mechanism would be wrong. Equivalently, if the global-scalar ablation matches the full per-node method, or if removing the noise-floor calibration or controlled contrast does not degrade performance, then node-level localization and the load-bearing assumption's repair are not doing the work we claim.

## References

1. Inverse VFX: Recovering Executable Effect Trees from Text and Video
