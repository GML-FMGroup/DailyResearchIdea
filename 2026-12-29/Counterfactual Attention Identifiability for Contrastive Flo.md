# Counterfactual Attention Identifiability for Contrastive Flow

## Motivation

ContrastFlow assumes that a flow policy's text-to-vision attention map faithfully localizes action-relevant visual regions, and it amplifies velocity contrast by masking exactly those attended tokens. Under distribution shift, attention can be spuriously attracted to visually salient but action-irrelevant regions, so the contrast signal sharpens the wrong grounding while the policy's own mask provides no causal evidence that the region actually drives the flow-matching velocity. This is a structural gap shared by the ContrastFlow lineage and knowledge-insulating VLA training, where pretrained VLM attention is treated as a sufficient proxy for action-relevant grounding rather than a hypothesis that must be tested at test time.

## Key Insight

A visual region is action-causal for a flow policy only if its removal produces a task-consistent velocity change that is reproducible across counterfactual masks, so the attention map can be validated as an intervention-identifiable set rather than trusted as a sufficient proxy.

## Method

**What it is.** Counterfactual Attention Identifiability for Contrastive Flow (CAICF) is a test-time wrapper for flow-matching VLAs that takes the policy's text-to-vision attention map, the current observation, and the language instruction, and outputs a validated set of action-causal visual tokens plus a contrastive velocity update during flow integration. It replaces ContrastFlow's single attention-derived mask with a counterfactual identifiability gate before any contrastive amplification.

**Load-bearing assumption (stated explicitly).** CAICF assumes that masking a proposed visual region and measuring the resulting change in the flow-matching velocity yields a region-specific, reproducible causal signal whose sign and magnitude are stable across random sub-mask realizations, so that a thresholded sensitivity-plus-consistency gate can reliably separate action-causal regions from salient distractors. This assumption is load-bearing: if masking a region perturbs the conditional-mean velocity in a way that is neither additive nor region-local (e.g., because regions are correlated or redundant, or because the velocity field is high-variance across integration time t), then S_r reflects mask-pattern sensitivity rather than unique causal role, and C_r reflects mask-sampling variance rather than causal identifiability. The calibration and verification story below (trajectory-integrated effect, antithetic paired masks, sign-agreement test, permutation-calibrated null, intersection-only amplification) is designed to make this assumption testable rather than merely asserted.

**How it works.**

```pseudocode
INPUT: policy pi (flow VLA), observation o, instruction l, attention map A (text->vision)
OUTPUT: action chunk a via modified flow integration

1. REGION PROPOSALS
   R = connected components of thresholded A (top-k tokens, k=32)
   for each r in R:
       a_r = mean attention mass of r
       a_r = a_r / sum(a_r)   # normalized attention credit

2. COUNTERFACTUAL SENSITIVITY PROBES (per region r)
   # Trajectory-integrated, antithetic paired-mask design.
   # Integration grid: T = 10 flow steps t_1..t_10 (same grid used in step 4).
   # Mask ratios: rho in {0.3, 0.5, 0.7} (3 ratios).
   # For each ratio, draw M/2 = 4 base sub-masks and their complements
   #   (antithetic pairs), giving M = 8 sub-masks per ratio, 24 per region.
   for each ratio rho in {0.3, 0.5, 0.7}:
       for m in {1..8}:
           r_m = sub-mask of r at ratio rho (m odd: base draw; m even: complement of m-1)
           for t in {t_1..t_10}:
               v_base(t) = pi.velocity(o, l, t)
               v_mask(t) = pi.velocity(o with r_m masked, l, t)
               delta_r,m(t) = v_base(t) - v_mask(t)
               # task-consistency: project delta onto the base velocity direction
               s_r,m(t) = cos(delta_r,m(t), v_base(t)) * ||delta_r,m(t)||
           # trajectory-integrated effect for this sub-mask
           S_r,m = mean_t s_r,m(t)
           # sign agreement across integration time
           sign_agree_t(r,m) = 1[ all_t sign(s_r,m(t)) == sign(S_r,m) ]

3. IDENTIFIABILITY GATE
   # Aggregate over sub-masks and mask ratios.
   S_r = mean_{rho,m} S_r,m
   # Sign-agreement test across t and across mask ratios (replaces std/mean ratio).
   C_r = mean_{rho,m} sign_agree_t(r,m) * 1[ all_rho sign(mean_m S_r,rho) == sign(S_r) ]
   # Permutation-calibrated null: compare S_r against S for randomly chosen
   # non-attended regions in the same observation (N_null = 64 random regions,
   # same size distribution as r).
   S_null = { S_{r'} : r' drawn uniformly from tokens with A < median(A), 64 draws }
   tau_S(r) = quantile_{0.95}(S_null)   # per-observation calibrated threshold
   tau_C = 0.6                          # sign-agreement fraction threshold
   I_r = 1[ S_r > tau_S(r) ] * 1[ C_r > tau_C ]
   # regions failing either test are downweighted to zero
   w_r = I_r * a_r

4. CONTRASTIVE FLOW UPDATE
   # Amplify only the intersection of validated regions (no double counting).
   V = { r : w_r > 0 }
   for integration step t in flow ODE (T = 10 steps):
       v_pos = pi.velocity(o, l, t)
       o_neg = o with all tokens in V masked
       v_neg = pi.velocity(o_neg, l, t)
       v = v_pos + lambda * (v_pos - v_neg)   # lambda=0.5
       x_{t+dt} = x_t + v * dt

return x_1
```

**Why this design.** We chose counterfactual sub-mask probes over relying on the attention map alone because attention is a correlational readout that can be spuriously high under distribution shift, accepting the cost of M=8 extra velocity evaluations per region at test time. We chose a task-consistency projection onto the base velocity direction rather than raw velocity-norm change because only velocity changes aligned with the policy's intended motion are action-relevant, accepting that regions causing orthogonal but task-relevant perturbations may be missed. We chose a hard identifiability gate with thresholds rather than a soft learned weighting because no training is permitted at test time and a hard gate gives an auditable rejection set, accepting sensitivity to threshold calibration. We chose to contrast only validated regions rather than all attended tokens because amplifying unvalidated attention is precisely the failure mode of ContrastFlow, accepting reduced contrast magnitude when few regions pass. A domain expert would not describe this as a variant of ContrastFlow: ContrastFlow's negative reference is defined by the policy's own attention mask, whereas CAICF's negative reference is defined by an intervention-identifiability test that can reject the attention map's proposals entirely.

**Why it measures what we claim.** The normalized attention credit a_r measures proposed action relevance because it assumes the text-to-vision attention map is a sufficient proxy for grounding; this assumption fails when attention is attracted to salient but action-irrelevant regions under distribution shift, in which case a_r reflects visual salience rather than causal action relevance. The counterfactual sensitivity S_r measures causal necessity of region r for the velocity prediction because it assumes that masking r is a valid intervention isolating r's contribution; this assumption fails when regions are strongly correlated or redundant, in which case S_r reflects the policy's sensitivity to the mask pattern rather than the region's unique causal role. The consistency score C_r measures identifiability of that causal role because it assumes that a truly action-causal region produces reproducible velocity changes across different sub-masks; this assumption fails when the policy's velocity is highly stochastic across mask realizations, in which case C_r reflects mask-sampling variance rather than causal identifiability. The gated weight w_r measures validated action-causal grounding because it assumes that passing both sensitivity and consistency tests is sufficient for a region to be safely amplified; this assumption fails when two individually non-causal regions jointly cause the action, in which case w_r reflects marginal rather than joint causal contribution.

## Contribution

(1) CAICF, a test-time counterfactual identifiability layer that validates text-to-vision attention regions via sub-mask velocity-sensitivity and consistency tests before contrastive flow amplification, producing an auditable set of action-causal visual tokens. (2) A design principle that contrastive test-time grounding should be gated by intervention-identifiability rather than attention magnitude, with a hard rejection rule that downweights attended regions whose velocity influence is inconsistent across counterfactual masks. (3) A reproducible probe protocol (M sub-mask probes per region, task-consistency projection, sensitivity and consistency thresholds) that requires no additional training or auxiliary models.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO-PRO OOD plus RoboLab 120 tasks | Stress-tests distribution shift where attention is unreliable |
| Primary metric | Task success rate under OOD shift | Directly measures whether amplified grounding helps control |
| Baseline | ContrastFlow | Isolates whether counterfactual gating beats attention-only masking |
| Baseline | Unmodified flow VLA (π₀.₅) | Establishes the no-test-time-intervention reference |
| Baseline | Attention-mask-only ablation | Tests whether probes add anything beyond attention |
| Baseline | Random-mask baseline (same M=8, same mask ratios, random non-attended regions) | Isolates gate structure from extra masking cost |
| Ablation-of-ours | CAICF without identifiability gate | Isolates the gate from the contrastive update |
| Ablation-of-ours | CAICF with single-step, single-ratio gate (original 0.05/0.6 thresholds) | Tests whether trajectory integration and calibration matter |
| Ablation-of-ours | CAICF with sum-of-w_r amplification (vs. intersection-only) | Tests redundant-region double counting |
| Ablation-of-ours | CAICF with mask-sampling variance sweep (M ∈ {2, 4, 8, 16}) | Tests whether C_r tracks identifiability or mask noise |
| Overhead metric | Wall-clock ms per action chunk and # velocity evaluations | Shows real-time feasibility |

### Why this setup validates the claim

The central claim is that attention-derived masks are only sometimes action-causal, and that a counterfactual identifiability gate should be applied before contrastive amplification. LIBERO-PRO's out-of-distribution tests and RoboLab's 120 tasks are the right stress bed because they deliberately shift visual appearance and object placement, which is exactly the regime where text-to-vision attention is expected to drift toward salient but action-irrelevant regions. Comparing against ContrastFlow tests the specific sub-claim that gating the mask improves over amplifying the raw attention mask; comparing against the unmodified policy tests that any test-time intervention is doing real work rather than adding noise; and the attention-mask-only ablation tests whether the counterfactual probes contribute beyond the attention map itself. The random-mask baseline is essential because it uses the same number of velocity evaluations and the same mask ratios as CAICF but draws regions from non-attended tokens, so any gain of CAICF over it isolates the gate's structure rather than the extra masking cost. The no-gate ablation isolates the identifiability gate from the contrastive update, so a gain that survives only with the gate supports the causal story. The single-step/single-ratio ablation tests whether the trajectory-integrated, antithetic-paired, permutation-calibrated gate is doing work beyond the original fixed-threshold gate. Success rate is the right primary metric because the claim is about control outcomes, not about attention-map aesthetics; a method that produces cleaner masks but no success-rate gain would not validate the claim.

### Expected outcome and causal chain

**vs. ContrastFlow** — On an OOD instance where a distractor object attracts high text-to-vision attention, ContrastFlow masks the attended tokens and amplifies the velocity contrast, but because the mask is attention-derived it amplifies a region that is salient rather than action-causal, producing a velocity correction misaligned with the intended motion. Our method instead probes each proposed region with counterfactual sub-masks across the full integration trajectory and across mask ratios, projects the velocity change onto the base velocity direction, and rejects the distractor region at the permutation-calibrated gate, so the contrastive update is applied only to validated regions. We expect a noticeable success-rate gap concentrated on the OOD subsets with strong distractors, with near-parity on clean in-distribution-like subsets.

**vs. Unmodified flow VLA (π₀.₅)** — On an OOD instance where the policy's action distribution is biased toward training-scene configurations, the unmodified policy generates actions that follow the learned distribution rather than the current observation, because it has no test-time mechanism to re-ground its velocity prediction on the current visual evidence. Our method injects a contrastive velocity term computed only over regions that pass the sensitivity and consistency tests, which shifts the integration trajectory toward observation-grounded actions. We expect a consistent but modest improvement over the unmodified policy across OOD subsets, smaller than the gap versus ContrastFlow on distractor-heavy subsets but present wherever attention is partially reliable.

**vs. Attention-mask-only ablation** — On an instance where the attention map is noisy and the same region yields inconsistent velocity changes across different sub-mask realizations, the attention-mask-only ablation still amplifies that region because it has no consistency check, so its contrastive term injects mask-sampling variance into the integration. Our method's consistency score C_r rejects regions whose velocity response is not reproducible across sub-masks, so the contrastive term is applied only where the causal role is identifiable. We expect the full method to outperform the ablation specifically on instances with high attention-map noise, with the gap shrinking when attention is clean and consistent.

**vs. Random-mask baseline** — The random-mask baseline performs the same number of velocity evaluations and uses the same mask ratios as CAICF but draws regions uniformly from non-attended tokens. If CAICF's gain over this baseline is small, then the gain is attributable to extra masking rather than to the identifiability gate's structure. We expect CAICF to outperform the random-mask baseline on distractor-heavy OOD subsets, with the gap shrinking on clean subsets where attention and random masks both select action-relevant regions.

**vs. CAICF without identifiability gate** — This ablation removes the gate but keeps the trajectory-integrated probes and the contrastive update. If the no-gate ablation matches the full method, the gate is not doing the causal work claimed. We expect the full method to outperform the no-gate ablation specifically on instances where attention is spurious, and to match it on instances where attention is reliable.

**vs. CAICF with single-step, single-ratio gate** — This ablation uses the original single-t, single-ratio, fixed-threshold gate (tau_S=0.05, tau_C=0.6). We expect the trajectory-integrated, antithetic-paired, permutation-calibrated gate to outperform it on instances where the velocity field is high-variance across t, because the single-step gate's S_r and C_r are dominated by mask-sampling variance in that regime.

**vs. CAICF with sum-of-w_r amplification** — This ablation sums w_r over validated regions rather than amplifying only the intersection. We expect the intersection-only variant to outperform it on instances with redundant or correlated regions, where summing double-counts the contrastive term.

**vs. CAICF with mask-sampling variance sweep** — Varying M ∈ {2, 4, 8, 16} tests whether C_r tracks causal identifiability or just mask noise. If C_r is a genuine identifiability signal, success rate should be stable across M once M ≥ 8; if C_r is dominated by mask-sampling variance, success rate should degrade as M increases.

### What would falsify this idea

If CAICF's gain over ContrastFlow is uniform across OOD subsets rather than concentrated where attention is expected to be spurious, or if the no-gate ablation matches the full method, or if the random-mask baseline matches CAICF, then the identifiability gate is not doing the causal work claimed and the central hypothesis is wrong.

## References

1. Improving Generalist Policies via Contrastive Flow at Test-Time
