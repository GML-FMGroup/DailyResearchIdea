# Graph-Consistent Preference Learning from Executable Visual Code

## Motivation

Code2Pref constructs preference pairs by controlled edits of SVG programs and screens them through code and visual checks, but each pair is consumed as an independent local comparison, so the reward model is never required to order the same rendered candidate consistently when it is reached through different edit paths, prompts, or transfer domains. The same structural gap recurs across multimodal preference optimization: CHiP and SymMPO learn from response-level or symmetric pair objectives whose supervision is local and does not constrain the ordering of a candidate relative to all others, and LLaVA-Critic supplies reward signals without any global ordering invariant. As a result, a model can fit every sampled pair while still reversing composed edits and producing margins that are inconsistent with the code-level constraint differences that generated them.

## Key Insight

Code-derived preference pairs are not independent samples but edges of a preference graph whose nodes are executable SVG programs, and the code exposes an edit-distance-derived constraint gap on each edge, so enforcing cycle-consistent ordering and margin consistency across composed edits turns local code supervision into a global calibrated ordering that pairwise DPO-style training cannot produce.

## Method

**What it is.** Graph-Consistent Code Preference Optimization (GCPO) takes a set of prompts, their executable SVG programs, and Code2Pref-style screened preference pairs, builds a directed preference graph whose nodes are rendered candidate programs and whose edges carry code-derived constraint gaps, and trains a reward model (initialized from an LMM critic backbone) with a pairwise ranking loss plus a graph transitivity regularizer and a margin-consistency regularizer, outputting a reward function whose ordering is consistent along all edit paths and whose reward differences track the code-level constraint gaps.

**Load-bearing assumption (stated explicitly).** GCPO assumes that the code-derived constraint gap between two SVG programs is a monotone, path-independent, perceptually faithful measure of preference strength, so that gaps compose additively along edit chains (gap(a,c) ≈ gap(a,b)+gap(b,c)) and a reward margin calibrated to that gap yields a globally consistent, perceptually correct ordering. This assumption is not taken on faith: it is checked by a held-out calibration study (Section: gap calibration) and by a rendering-divergence diagnostic that flags pairs where the visual ordering and the code ordering disagree; the margin-consistency term is written as an ordinal (monotone-in-gap) hinge rather than a squared loss to a fixed scale, so the transitivity hinge remains valid even if the code gap is only ordinally, not cardinally, faithful to perception.

**How it works.**

```pseudocode
# Phase 1: graph construction from Code2Pref pairs
Input: prompts P, SVG programs S, screened pairs {(s+, s-, prompt)} from Code2Pref
for each screened pair (s+, s-, p):
    gap = constraint_gap(s+, s-, p)      # normalized code-level constraint difference in [0,1]
    add node s+, node s-; add directed edge s- -> s+ with weight gap
# Phase 2: composition closure
for each pair of edges (a -> b, b -> c) sharing node b and same prompt family (cosine sim of prompt embeddings >= 0.8):
    add transitive edge a -> c with composed gap = min(gap(a,b) + gap(b,c), 1.0)
    mark edge as composed=True
# Phase 3: cycle detection and repair
find directed cycles in graph; for each cycle, drop the edge with the smallest |gap| and mark it as a negative-consistency witness
# Phase 4: reward model training
Initialize reward model R from LMM critic backbone (LLaVA-Critic-style)
for each training step:
    sample a batch of direct edges E_d and composed edges E_c
    L_pair = mean over E_d of -log sigmoid(beta * (R(s+) - R(s-)))
    L_trans = mean over E_c of relu(R(s-) - R(s+) + gamma)   # transitivity hinge, gamma=0.1
    L_margin = mean over all edges of relu( (R(s+) - R(s-)) - lambda * gap )^2   # lambda=1.0, margin calibration
    L = L_pair + alpha * L_trans + mu * L_margin             # alpha=0.5, mu=0.3
    update R by gradient descent on L
# Phase 5: evaluation
score held-out candidates; check fraction of satisfied transitive triples and margin-gap correlation
```

**Gap calibration (verification of the load-bearing assumption).** Before Phase 4, on a held-out subset of 512 screened pairs (stratified across prompt families), we measure the Spearman rank correlation between constraint_gap and (i) human preference judgments and (ii) LLaVA-Critic preference judgments; we also measure the fraction of pairs where the visual ordering (render-difference check) disagrees with the code ordering (rendering-divergence diagnostic). Pairs flagged by the diagnostic are excluded from the margin-consistency term and reported separately. The margin-consistency term is an ordinal hinge: relu((R(s+) - R(s-)) - lambda * gap)^2 penalizes only violations of the gap ordering, not deviations from a fixed cardinal scale, so a non-additive or non-cardinal gap does not inject bias into the learned ordering.

**Why this design.** We chose to build an explicit preference graph over rendered SVG program nodes rather than augmenting Code2Pref's pair sampler with more negatives, because the failure is not a shortage of pairs but the absence of any constraint linking pairs that share a node; the cost is that graph construction requires prompt-family clustering and cycle repair, which can discard informative edges. We chose a hinge transitivity loss on composed edges over a full listwise ranking loss because composed edges are sparse and noisy, so a hinge tolerates occasional bad transitive edges while still penalizing reversals, accepting that it gives a weaker signal than listwise supervision on dense subgraphs. We chose to calibrate reward margins to the code-derived constraint gap with an ordinal hinge rather than a ranking-only objective because the code exposes a quantitative difference that a pure ordering loss would ignore, accepting the risk that the gap normalization is imperfect and injects bias. This is not a variant of CHiP or SymMPO: CHiP adds cross-modal and hierarchical textual preference modules over response/segment/token levels, and SymMPO adds symmetric pair and margin-consistency losses over paired responses, whereas GCPO operates on a graph of executable program nodes and enforces global cycle-consistent ordering across composed edits, a structural property neither method produces.

**Why it measures what we claim.** The transitivity hinge on composed edges measures global ordering consistency because a composed edge a -> c is only added when a -> b and b -> c share a node under the same prompt family, making the ordering constraint a direct consequence of the edit composition; this assumption fails when the prompt-family clustering merges semantically distinct prompts, in which case the hinge reflects spurious cross-prompt ordering rather than compositional consistency. The margin-consistency loss measures calibrated preference strength because the code-derived constraint gap is computed from the executable difference between the two SVG programs, making the reward difference a function of an inspectable code quantity; this assumption fails when visual rendering diverges from code attributes (e.g., occlusion or styling interactions), in which case the margin reflects code-level rather than perceptual preference. The cycle-repair step measures the reliability of the preference graph because a directed cycle is a logical contradiction in the ordering, making its removal a necessary condition for a consistent reward; this assumption fails when a cycle arises from noisy screening rather than a true contradiction, in which case dropping the smallest-gap edge removes a valid comparison instead of a bad one.

## Contribution

(1) GCPO, a preference-graph training framework that turns Code2Pref's independent SVG edit pairs into a directed graph with composed transitive edges and code-derived constraint gaps, and trains a reward model with transitivity and margin-consistency regularizers. (2) A design principle showing that code-exposed constraint gaps can serve as calibrated margin targets for multimodal reward models, enabling global ordering consistency across composed edits and prompt families rather than only pairwise fit. (3) A graph-construction and cycle-repair procedure for executable visual preference data that produces a reusable preference graph artifact for reward-model training and evaluation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Code2Pref SVG preference pairs | Executable code exposes constraint gaps and edit paths |
| Dataset (transfer) | RLAIF-V-Bias and LLaVA-Critic preference pairs | Tests whether cycle-consistent ordering is a general alignment primitive |
| Primary metric | Transitive-triple satisfaction rate | Directly measures global ordering consistency claimed by method |
| Secondary metric | Margin-gap Spearman correlation | Measures whether reward differences track code-level constraint gaps |
| Diagnostic metric | Rendering-divergence rate | Flags pairs where visual and code orderings disagree |
| Baseline | Code2Pref reward model | Tests whether graph structure adds beyond screened pairs |
| Baseline | CHiP | Tests cross-modal/hierarchical DPO alternative |
| Baseline | SymMPO | Tests symmetric-pair margin-consistency alternative |
| Ablation-of-ours | GCPO without transitivity hinge | Isolates graph-composition contribution |
| Ablation-of-ours | GCPO with squared (cardinal) margin loss | Tests whether ordinal hinge is necessary |
| Sensitivity | Prompt-family threshold 0.6–0.95; gap normalization schemes | Tests robustness of graph construction heuristics |

### Why this setup validates the claim

The central claim is that a preference graph over executable SVG program nodes, with composed edges and margin calibration, yields a reward ordering that is globally consistent along edit paths and whose differences track code-level constraint gaps. Code2Pref pairs are the right substrate because each pair carries an inspectable constraint gap, so the same data can test both ordering consistency and margin calibration. Code2Pref's own reward model tests whether the graph adds anything beyond screened pairs; CHiP and SymMPO test whether the claimed structural property is already obtained by cross-modal/hierarchical or symmetric-pair DPO objectives. The no-transitivity ablation isolates whether composed-edge supervision, rather than the base pairwise loss or margin term, produces the consistency gain. The RLAIF-V-Bias and LLaVA-Critic transfer datasets test whether cycle-consistent ordering is a general alignment primitive rather than an SVG-specific artifact. Transitive-triple satisfaction rate is the right primary metric because it directly operationalizes the predicted effect—a reward that respects a→b and b→c must also rank a above c—and it is detectable only if the graph machinery works; a method that merely improves pairwise accuracy without global consistency would not move this metric. The margin-gap Spearman correlation and rendering-divergence diagnostic operationalize the load-bearing assumption that the code gap is perceptually faithful; if the diagnostic flags a large fraction of pairs, the margin term is reported on the unflagged subset only.

### Expected outcome and causal chain

**vs. Code2Pref reward model** — On a case where two screened pairs share a node (s→a and a→b) but no direct s→b pair exists, the baseline produces an ordering that satisfies each pair locally yet can reverse s versus b because its pairwise loss never links them. Our method instead adds the composed edge s→b with a composed gap and penalizes reversal through the transitivity hinge, so we expect a noticeable gain in transitive-triple satisfaction concentrated on triples whose closure edge was composed, with near-parity on triples already covered by direct pairs.

**vs. CHiP** — On a case where the preference signal requires comparing two rendered programs that differ only in a structural code attribute (e.g., a constraint-satisfying edit), CHiP produces a reward driven by response/segment/token textual preferences and cross-modal alignment, because its modules operate over textual preference granularity rather than executable program nodes. Our method instead ranks rendered program nodes and calibrates margins to the code-derived gap, so we expect higher transitive-triple satisfaction and stronger margin-gap correlation on code-structured subsets, while CHiP may remain competitive on purely textual hallucination subsets.

**vs. SymMPO** — On a case where symmetric preference pairs exist but a chain of edits spans three programs, SymMPO produces consistent margins within each symmetric pair but no constraint across pairs, because its margin-consistency loss regulates only paired responses. Our method instead composes edges across shared nodes and enforces a hinge on the composed edge, so we expect SymMPO to match us on direct-pair margin calibration but fall behind on transitive-triple satisfaction for chains of length two or more.

**vs. GCPO without transitivity hinge** — On a case where composed edges are sparse and noisy, the ablation produces a reward that fits direct pairs and margin calibration but drifts on composed triples, because nothing penalizes reversal along composed paths. Our method instead applies the hinge to composed edges, so we expect the ablation to show a clear drop in transitive-triple satisfaction while retaining similar direct-pair accuracy and margin-gap correlation, isolating the graph-composition contribution.

**vs. GCPO with squared (cardinal) margin loss** — On a case where the code gap is only ordinally faithful to perception (rendering divergence), the squared-loss variant injects bias by forcing reward differences to a fixed lambda*gap scale, whereas the ordinal hinge penalizes only gap-ordering violations. We expect the ordinal hinge to match or exceed the squared variant on transitive-triple satisfaction and margin-gap Spearman correlation, with the gap widening on the rendering-divergence-flagged subset.

**Transfer to RLAIF-V-Bias and LLaVA-Critic pairs** — On non-SVG preference pairs where no code gap exists, we replace the margin term with a rank-only transitivity hinge and expect a smaller but positive gain in transitive-triple satisfaction over the corresponding pairwise baselines, testing whether cycle-consistent ordering is a general alignment primitive.

### What would falsify this idea

If the gain in transitive-triple satisfaction is uniform across all triples rather than concentrated on triples whose closure edge was composed, or if margin-gap correlation improves without any corresponding improvement in triple satisfaction, then the graph-consistency mechanism is not what produces the effect and the central claim is wrong. If the rendering-divergence diagnostic flags a large fraction of pairs and the ordinal hinge does not outperform the squared variant on the unflagged subset, the load-bearing assumption that the code gap is perceptually faithful is unsupported.

## References

1. Code2Pref: Visual Code as an Interface for Constructing Multimodal Preference
