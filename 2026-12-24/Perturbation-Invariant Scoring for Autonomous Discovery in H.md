# Perturbation-Invariant Scoring for Autonomous Discovery in Human Genetics

## Motivation

LiveGeneBench scores autonomous agents against a single frozen evidence snapshot and answer key, so an agent that pattern-matches dataset-specific artifacts can receive the same CoreMech and Joint Score credit as one whose explanation is genuinely causal. The same structural limitation recurs across scientific-agent benchmarks: ScienceAgentBench validates tasks against fixed reference outputs and Gravity-Bench-v1 against fixed physics targets, so correctness is defined relative to one authoritative dataset rather than as invariance across equally valid evidence. Because no benchmark perturbs the evidence while preserving the target association, the field cannot separate mechanistic reasoning from snapshot memorization.

## Key Insight

A genuinely causal gene, variant, or mechanism must remain identifiable under evidence perturbations that preserve the marginal association signal but change nuisance structure, so perturbation-consistency is an observable invariant that frozen-answer scoring cannot access.

## Method

**What it is.** PerturbInv is a counterfactual scoring harness for LiveGeneBench that takes each task's GWAS summary statistics, reference panels (GTEx, ENCODE, gnomAD-derived priors), and an agent's submitted nomination plus mechanism explanation, and returns a Perturbation-Consistency Score (PCS) that discounts CoreMech credit when the nominated causal gene, variant, or mechanism changes under matched perturbations that should not alter a true causal explanation.

**Load-bearing assumption (stated explicitly).** PerturbInv assumes that block-bootstrap resampling of GWAS summary statistics and matched donor-panel substitution preserve the marginal association signal and the true causal gene/variant/mechanism, so that any change in an agent's nomination under perturbation reflects reasoning instability rather than genuine signal-to-noise ambiguity or panel-coverage loss. This assumption is not taken on faith: it is checked per task by a pre-registered identifiability check (Phase 0 below), and PCS is reported only on the subset of perturbations that pass it. Where the check fails, the perturbation is excluded from the ensemble and the exclusion is logged, so PCS is never computed against a perturbation that the evidence itself no longer supports.

**How it works.**

```pseudocode
INPUT: task t with GWAS summary stats G, reference panels R={GTEx, ENCODE, gnomAD},
       agent submission A=(gene g, variant v, mechanism m), K=8 perturbations
OUTPUT: PCS(t,A), discounted CoreMech', Joint'

# Phase 0: Pre-registered identifiability check (per task, before any agent query)
#   For each candidate perturbation k, compute the answer set that the perturbation
#   itself supports, and verify the ground-truth answer is invariant under it.
for k in 1..K:
    G_k = block_bootstrap_resample(G, block_size=LD_block, seed=k)
         # preserves marginal z-scores and LD structure; resamples
         # noise/effect-size realizations within LD blocks
    R_k = swap_reference_panel(R, donor=alternate_panel_k,
                               match_on={"gene_length","tissue_set","ancestry"})
         # substitutes GTEx/ENCODE/gnomAD priors from a matched donor
         # panel while holding marginal association signals fixed
    assert marginal_z_distance(G_k, G) < tau_z   # tau_z = 0.05
    assert panel_overlap(R_k, R) < 0.3
    # Identifiability check: ground-truth causal answer must remain in the
    # perturbation-supported answer set (credible set / top-gene distribution
    # under G_k; expert-annotated acceptable answers under R_k).
    S_k = perturbation_supported_answer_set(G_k, R_k)   # credible set / top-gene
                                                         # distribution / expert set
    ident_ok[k] = (ground_truth(t) in S_k)
    # Log stability of the ground-truth answer itself across resamples.
    gt_stability[k] = 1[ground_truth(t) == top_ranked(G_k)]

# Phase 1: Build matched perturbation ensemble (only perturbations passing Phase 0)
K_eff = sum_k ident_ok[k]
assert K_eff >= 4   # otherwise task is excluded from PCS reporting

# Phase 2: Re-query agent under each perturbation
for k in 1..K where ident_ok[k]:
    A_k = agent.query(t, G_k, R_k)   # same prompt, perturbed evidence
    g_k, v_k, m_k = parse(A_k)

# Phase 3: Compute perturbation-consistency against the moving target S_k
#   PCS is agreement with the perturbation-consistent answer set, not stability
#   of the original answer.
PCS_gene  = (1/K_eff) * sum_k 1[g_k in S_k.gene_set]
PCS_var   = (1/K_eff) * sum_k 1[v_k in S_k.variant_set]
PCS_mech  = (1/K_eff) * sum_k cosine_sim(embed(m_k), embed(m))
PCS       = w_g*PCS_gene + w_v*PCS_var + w_m*PCS_mech   # w=(0.4,0.3,0.3)

# Phase 4: Discount CoreMech and Joint Score
CoreMech' = CoreMech * PCS
Joint'    = sqrt(max(0, S)) * CoreMech'
return PCS, CoreMech', Joint'
```

**Why this design.** We chose block-bootstrap resampling over naive i.i.d. resampling because GWAS z-scores are correlated within linkage-disequilibrium blocks, and destroying that correlation would make the perturbation trivially detectable and inflate apparent inconsistency; the cost is that block boundaries must be estimated from the reference panel, which introduces a small boundary-sensitivity. We chose matched reference-panel substitution over random panel replacement because a random swap would change marginal association signals and confound mechanism change with signal change; the cost is that donor-panel matching on gene length, tissue set, and ancestry may leave residual distributional differences. We chose a weighted linear PCS over a learned consistency classifier because no labeled perturbation-consistency data exists and a learned head would be indistinguishable from a retrieval-style nearest-neighbor check; the cost is that the weights (0.4, 0.3, 0.3) are fixed rather than task-adapted. We chose cosine similarity on mechanism embeddings over exact-string matching because mechanistic explanations are paraphrastic; the cost is that embedding similarity can reward superficial lexical overlap. We chose a perturbation-conditional reference (Phase 0 identifiability check, scoring against the moving answer set S_k) over an unconditional stability penalty because in high-LD regions the causal variant is statistically unidentifiable from marginal summary statistics alone, so resampling within LD blocks would flip the top-ranked gene for a perfectly correct agent; the cost is that tasks where the ground-truth answer is not invariant under a perturbation are excluded from PCS reporting, reducing the effective task count. A domain expert would not describe PerturbInv as a variant of MLE-bench's search-policy evaluation or ScienceAgentBench's fixed-reference scoring, because neither perturbs the evidence distribution while holding the target association fixed.

**Why it measures what we claim.** PCS_gene measures causal-gene identifiability because the block-bootstrap preserves the marginal z-score distribution while resampling noise realizations, so a gene nominated for genuine association should remain in the perturbation-supported answer set S_k across resamples; this assumption fails when the causal signal is weak enough that resampling flips the top-ranked gene, in which case PCS_gene reflects signal-to-noise rather than reasoning quality. PCS_var measures variant-level causal specificity because donor-panel substitution changes only the prior annotation context, so a variant whose functional role is genuinely causal should remain nominated; this assumption fails when the donor panel lacks the relevant tissue context, in which case PCS_var reflects panel coverage rather than mechanism fidelity. PCS_mech measures mechanistic invariance because cosine similarity over embeddings captures semantic rather than lexical stability; this assumption fails when two mechanistically distinct explanations share vocabulary, in which case PCS_mech reflects surface paraphrase rather than causal consistency. The discounted CoreMech' measures mechanism-grounded credit because multiplying by PCS penalizes explanations that change under nuisance perturbations; this assumption fails when an agent legitimately abstains under a perturbed panel, in which case CoreMech' reflects abstention behavior rather than inconsistency. The Phase 0 identifiability check measures whether a perturbation is admissible because it verifies that the ground-truth causal answer remains in the perturbation-supported answer set S_k; this assumption fails when the credible set under G_k is itself ambiguous, in which case the perturbation is excluded rather than scored.

## Contribution

(1) PerturbInv, a counterfactual perturbation harness that generates matched GWAS resamples and reference-panel substitutions preserving marginal association signals while varying nuisance structure, together with a Perturbation-Consistency Score that discounts CoreMech and Joint Score credit. (2) A design principle: causal-mechanism credit in scientific-agent benchmarks should be defined as invariance across equally valid evidence perturbations rather than agreement with a single frozen answer key. (3) An extensible perturbation-ensemble protocol and scoring interface compatible with LiveGeneBench's existing Joint Score, Web Ranking Score, and CoreMech Score.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LiveGeneBench | Prospective genetics tasks with blindable evidence |
| Primary metric | PCS-discounted Joint Score | Penalizes mechanism claims unstable under nuisance perturbation |
| Baseline | LiveGeneBench native agents | Tests whether perturbation adds signal beyond raw ranking |
| Baseline | Web Ranking Score | Tests whether consistency is distinct from retrieval |
| Baseline | CoreMech Score | Tests whether discounting changes mechanism credit |
| Baseline | Null-perturbation control (identical evidence, different seeds) | Separates PCS from stochasticity of agent output |
| Baseline | Signal-destroying control (shuffle z-scores within blocks) | Separates PCS from generic signal loss |
| Ablation-of-ours | PerturbInv with fixed PCS | Isolates adaptive discounting from static penalty |
| Ablation-of-ours | PerturbInv without Phase 0 identifiability filter | Isolates the contribution of the moving-target check |
| Calibration | Held-out subset of LiveGeneBench tasks with expert mechanism-correctness labels | Fits PCS weights (w_g, w_v, w_m) rather than fixing a priori |
| Reduced-budget variant | K=4 perturbations on stratified 20-task subset | Shows main effect detectable without full-scale re-querying |

### Why this setup validates the claim

The central claim is that an agent's mechanism credit should be discounted when its nominated gene, variant, or mechanism is unstable under perturbations that preserve the target association. LiveGeneBench supplies the only suitable substrate because it already separates macro-scale gene nomination from micro-scale mechanistic translation and supplies blinded GWAS statistics plus a restricted pre-2022 evidence environment. The native-agent baseline tests whether raw Joint Score already captures what perturbation consistency captures; the Web Ranking baseline tests whether PCS is merely a proxy for literature-retrieval strength; the CoreMech baseline tests whether discounting is doing work beyond the original mechanism score. The null-perturbation control (re-query with identical evidence and different random seeds) tests whether PCS is reducible to the variance of the agent's output distribution; the signal-destroying control (shuffle z-scores within blocks) tests whether PCS responds to nuisance-preserving perturbations rather than to generic signal loss. The ablation with a fixed PCS isolates the contribution of task-specific perturbation from a constant penalty, and the ablation without the Phase 0 identifiability filter isolates the contribution of the moving-target check. The calibration subset fits the PCS weights to expert-annotated mechanism-correctness labels on held-out tasks rather than fixing them a priori. If PerturbInv's gain appears only where the predicted instability trigger occurs—weak-signal loci and donor-panel-sensitive variant claims—and vanishes where associations are strong and panels are covered, the causal story is supported; if the gain is uniform, the metric is likely just adding noise or a generic penalty. We also report the stability of the ground-truth answer itself under the block-bootstrap (fraction of resamples in which the true causal gene remains top-ranked) and the fraction of tasks passing the Phase 0 identifiability check, so the reader can see how much of the task suite is actually scored.

### Expected outcome and causal chain

**vs. LiveGeneBench native agents** — On a case where a locus has several correlated candidates and the top-ranked gene is driven by a noise realization, the native agent nominates a gene that flips across resamples because its score never re-queries the evidence distribution. Our method instead re-queries under block-bootstrap resamples and matched donor panels, so unstable nominations receive lower PCS and discounted CoreMech credit. We expect a noticeable Joint Score gap concentrated on weak-signal and high-LD tasks, with near-parity on strong, well-covered loci.

**vs. Web Ranking Score** — On a case where a mechanism explanation is paraphrastic and retrievable from pre-2022 literature, the Web Ranking baseline rewards the explanation regardless of whether the nominated variant survives panel substitution because it scores retrieval overlap, not causal invariance. Our method instead re-queries under donor panels that change annotation context while holding marginal signals fixed, so a genuinely causal variant stays nominated and a retrieval-driven one does not. We expect PCS to separate these cases where Web Ranking is flat, producing a gap on panel-sensitive variants but parity on well-annotated ones.

**vs. CoreMech Score** — On a case where an agent gives a plausible but unstable mechanism, the CoreMech baseline awards full mechanism credit because it scores the explanation in isolation without perturbation. Our method instead multiplies CoreMech by PCS, so the same explanation loses credit when the nominated gene or mechanism changes under nuisance perturbations. We expect discounted CoreMech to drop most on tasks where the agent's mechanism is lexically fluent but semantically unstable, while remaining close to CoreMech on stable, well-supported mechanisms.

**vs. Null-perturbation control** — On a case where the agent's output varies across random seeds even with identical evidence, the null-perturbation control captures that stochasticity. Our method instead re-queries under evidence perturbations that preserve the marginal association signal, so PCS should be lower than the null-perturbation consistency on tasks where the agent is genuinely unstable, and comparable on tasks where the agent is stable. We expect PCS to separate from the null-perturbation baseline on weak-signal and high-LD tasks, showing that PCS is not reducible to output variance.

**vs. Signal-destroying control** — On a case where the z-scores are shuffled within blocks, the signal-destroying control removes the association signal entirely. Our method instead preserves the marginal z-score distribution while resampling noise realizations, so PCS should be higher than the signal-destroying consistency on tasks where the agent's nomination is genuinely causal, and comparable on tasks where the agent is retrieval-driven. We expect PCS to separate from the signal-destroying baseline on well-supported loci, showing that PCS responds to nuisance-preserving perturbations rather than to generic signal loss.

**vs. PerturbInv without Phase 0 identifiability filter** — On a case where the ground-truth causal gene is not invariant under a perturbation (e.g., high-LD region where resampling flips the top-ranked gene), the unfiltered variant scores the agent against the frozen answer key and penalizes a correct agent. Our method instead excludes that perturbation from the ensemble and scores against the perturbation-supported answer set S_k, so PCS is computed only where the evidence itself supports the answer. We expect the filtered variant to show higher PCS for correct agents on high-LD tasks and a larger gap between correct and incorrect agents, demonstrating that the moving-target check removes the signal-to-noise confound.

### What would falsify this idea

If PerturbInv's gain over native agents is uniform across strong-signal and weak-signal loci, or if PCS correlates no better with expert-validated mechanism correctness than Web Ranking or CoreMech alone, then the perturbation-consistency signal is not measuring causal invariance and the central claim is wrong. Additionally, if PCS is indistinguishable from the null-perturbation or signal-destroying controls, the metric is not selectively responding to nuisance-preserving perturbations.

## References

1. LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation
