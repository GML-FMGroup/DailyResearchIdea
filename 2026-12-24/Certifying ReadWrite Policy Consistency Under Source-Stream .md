# Certifying Read/Write Policy Consistency Under Source-Stream Shift in Simultaneous Translation

## Motivation

Simultaneous translation training pipelines increasingly rely on offline supervision to shape online read/write decisions, but both SIBS in Confucius4-T3PO and the preference-prompt construction in SimulPL assume that segment- or aspect-level supervision transfers to the streaming decision distribution without testing that transfer. Structurally, the offline segmentation and the online policy are optimized on different conditioning distributions—static segment boundaries versus prefix-conditioned streaming prefixes—so a policy can fit the supervised segments while its commit timing drifts when domain, speaking rate, or language pair shifts. This leaves deployments with no certificate that the learned read/write policy still reflects the supervision it was trained on.

## Key Insight

A read/write policy is certified against its offline supervision only if, at matched information states, the online policy's commit decision is invariant to counterfactual re-segmentation of the same source stream; distribution shift breaks this invariance in a measurable, repairable way.

## Method

**What it is.** We introduce SCoPE (Supervision-to-Policy Consistency Evaluation and Enforcement), a training-and-audit loop that takes a SiMT model trained on SIBS segment-aligned data and SimulPL-style preference prompts, and outputs (i) a counterfactual re-segmentation consistency score per shift stratum and (ii) a shift-robustly regularized read/write policy. Inputs are the source stream, the offline segment supervision, the online prefix-conditioned commit distribution, and a frozen reference translator used as an external commit oracle. Outputs are a certified consistency profile and an updated policy.

**Load-bearing assumption (stated explicitly).** SCoPE assumes that re-segmenting the same source stream preserves the information available at matched prefix states AND leaves the oracle's achievable-latency frontier unchanged, so that any change in the online commit decision under counterfactual re-segmentation is attributable to offline boundary artifacts rather than to legitimate, information-driven latency adaptation. This assumption is verified per re-segmentation (Phase 2a) rather than assumed; re-segmentations that shift the oracle frontier are rejected from the audit and from the penalty.

**How it works.**

```pseudocode
PHASE 1 — Offline supervision (retained from prior work)
  S_seg  = SIBS(source, target_model)            # segment-aligned data
  P_pref = preference_prompts(first 4 SimulPL aspects)
  Train base policy pi_0 on (S_seg, P_pref)

PHASE 2 — Counterfactual re-segmentation audit
  # External, segmentation-invariant commit oracle (frozen reference translator T_ref)
  # o(x, t) = minimal prefix length t* at which COMET(T_ref(x[1:t]), T_ref(x)) >= theta
  # theta = 0.85 COMET; t* computed independently of the segmenter
  For each source stream x and each shift stratum s in {domain, rate, langpair}:
    for k in 1..K (K=8) re-segmentations:
      x_k = resample_boundaries(x, rate_shift=r_k, domain_shift=d_k)
      h_t = prefix_state(x_k, t)               # matched information state
      # Phase 2a — frontier verification (reject r_k that shift achievable latency)
      if |o(x_k, t) - o(x, t)| > eps (eps = 1 token):
        reject x_k; continue                 # legitimate latency adaptation, not artifact
      a_off = 1[t >= o(x_k, t)]                # oracle commit decision (external reference)
      a_on  = argmax pi_0(a | h_t)             # online commit
      delta_k = 1[a_off != a_on]
    C_s = mean_k delta_k                        # consistency score (oracle-verified only)
  Report C_s per stratum; flag strata with C_s > tau (tau=0.15)
  # Diagnostic: recompute prefix_state vs hold fixed to quantify state-construction noise
  C_s_fixed = same audit with h_t held fixed across re-segmentations
  C_s_recomp = same audit with h_t recomputed; report both

PHASE 3 — Shift-robust policy regularization
  L_total = L_task + lambda * L_consistency
  L_consistency = E_{x,s}[ max(0, C_s - tau) ]  # hinge on oracle-verified stratum score
  Update pi_0 -> pi_1 with L_total (lambda=0.5)
  Re-audit; iterate until C_s <= tau or 3 rounds
```

**Why this design.** We chose counterfactual re-segmentation over held-out segment accuracy because held-out accuracy measures fit to the offline boundary distribution rather than invariance of the online commit decision, accepting the cost of K=8 resamplings per stream and the assumption that boundary resampling is a valid intervention on the conditioning distribution. We chose a stratum-level hinge penalty over a per-example consistency loss because shift is a distributional property and per-example penalties can be satisfied by memorizing boundary artifacts, accepting coarser credit assignment. We chose to keep SIBS and the SimulPL preference prompts unchanged as the supervision source rather than replacing them, because the contribution is a certification loop layered on existing supervision, accepting that any bias inherited from the target-model self-segmentation in SIBS remains and is only detected, not removed. We chose an external oracle (frozen reference translator's minimal-prefix commit) over the policy's own label-conditioned output as the reference for a_off because the latter is self-referential and measures nothing about whether the online policy still reflects the supervision; the oracle is computed independently of the segmenter and is therefore a segmentation-invariant reference. We chose to verify the oracle frontier per re-segmentation (Phase 2a) because re-segmenting at rate_shift r_k can change the achievable latency, in which case disagreement reflects legitimate latency adaptation rather than inconsistency; rejecting frontier-shifting r_k keeps C_s attributable to boundary artifacts. A domain expert would not describe this as a variant of SIBS or SimulPL: those methods construct supervision, whereas SCoPE constructs an invariance test between supervision and online decisions and a distribution-shift-aware penalty that neither method contains.

**Why it measures what we claim.** The counterfactual re-segmentation disagreement rate C_s measures supervision-to-policy consistency because, under the assumption that re-segmenting the same source stream preserves the information available at matched prefix states and leaves the oracle's achievable-latency frontier unchanged, a policy whose online commit decision is invariant to segmentation is one whose decisions do not depend on offline boundary artifacts; this assumption fails when re-segmentation also changes the achievable latency, in which case C_s reflects legitimate latency adaptation rather than inconsistency — which is why Phase 2a rejects frontier-shifting re-segmentations and why C_s_fixed vs C_s_recomp separates state-construction noise from policy inconsistency. The stratum-level hinge penalty measures shift robustness because, under the assumption that shift strata are exchangeable with deployment shift, driving C_s below tau on training strata transfers to unseen shift; this assumption fails when deployment shift is out-of-stratum (e.g., a new language pair), in which case the penalty reflects in-stratum regularization only. The matched-information-state comparison (h_t held fixed across re-segmentations) measures causal dependence of the commit decision on segmentation because it intervenes only on the boundary variable; this assumption fails when the prefix state itself is recomputed differently across re-segmentations, in which case the metric reflects state-construction noise rather than policy inconsistency — quantified by reporting C_s_fixed alongside C_s_recomp.

## Contribution

['SCoPE, a counterfactual re-segmentation audit that computes a per-stratum supervision-to-policy consistency score by comparing offline-supervised and online commit decisions at matched prefix information states.', 'A distribution-shift-aware training loop that converts stratum-level consistency violations into a hinge-regularized policy update, producing read/write policies whose commit timing is certified invariant to re-segmentation under domain, speaking-rate, and language-pair shift.', 'An analysis protocol that separates genuine policy inconsistency from legitimate latency adaptation by holding the prefix information state fixed across counterfactual segmentations.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Zh→En, De→En, En→Zh SiMT streams with shift strata | Matches SimulPL languages; enables rate, domain, langpair strata |
| Primary metric | C_s disagreement rate at matched prefix states (oracle-verified) | Directly measures supervision-to-policy consistency under intervention |
| Secondary metric | C_s_fixed vs C_s_recomp (state-construction noise diagnostic) | Separates policy inconsistency from prefix-state recomputation noise |
| Baseline | SIBS-trained base policy | Tests whether consistency audit adds beyond segment supervision |
| Baseline | SimulPL preference-optimized policy | Tests whether latency-preference alignment alone yields invariance |
| Baseline | Confucius4-T3PO | Tests against Pareto quality–latency policy optimization |
| Ablation-of-ours | SCoPE without stratum hinge penalty | Isolates the shift-robust regularization contribution |
| Ablation-of-ours | SCoPE with self-referential a_off (original) vs oracle a_off | Isolates the external-oracle repair |
| Ablation-of-ours | SCoPE without Phase 2a frontier verification | Isolates the latency-adaptation confound control |

### Why this setup validates the claim

The central claim is that SCoPE's re-segmentation audit detects and then reduces dependence of online READ/WRITE decisions on offline boundary artifacts, and that a stratum-level hinge transfers better than per-example or no penalty. The SIBS-trained policy is the right baseline because it shares our supervision source, so any C_s gap isolates the audit-and-enforcement loop rather than supervision quality. SimulPL tests whether preference alignment on latency already induces invariance; if it does, our contribution is redundant. Confucius4-T3PO tests whether a Pareto-optimized policy is inherently shift-robust. The ablation without the hinge penalty separates detection from correction: if C_s drops only when the penalty is present, the mechanism is the penalty, not mere re-auditing. The oracle-vs-self-referential ablation tests whether the external commit oracle is what makes C_s attributable to supervision-to-policy inconsistency rather than to the policy's own label-conditioned output. The Phase 2a ablation tests whether rejecting frontier-shifting re-segmentations is what separates legitimate latency adaptation from boundary-artifact dependence. C_s is the right primary metric because it is computed at matched information states across counterfactual re-segmentations against an external oracle, so it directly operationalizes the invariance claim rather than correlating with it through BLEU or latency, which can improve for reasons unrelated to segmentation dependence. A uniform C_s reduction across all strata, including those below tau at baseline, would indicate the metric is not tracking the predicted failure mode.

### Expected outcome and causal chain

**vs. SIBS-trained base policy** — On a stream where the offline segmenter places a boundary mid-clause, the baseline commits at that artifact boundary because its policy was fit to those segment labels, producing a_on ≠ a_off (oracle commit) and elevated C_s in the rate-shift stratum. Our method re-segments the same stream K times at matched prefix states, rejects re-segmentations that shift the oracle frontier, flags the stratum where disagreement concentrates, and applies the hinge penalty, so the online commit becomes invariant to boundary placement. We expect a noticeable C_s reduction concentrated in high-rate-shift strata with near-parity on low-shift strata, and a smaller quality cost than the baseline's artifact-driven commits.

**vs. SimulPL preference-optimized policy** — On a domain-shift instance with unfamiliar phrasing, the SimulPL policy delays or advances commits to satisfy its latency preference, but that preference is optimized over the original segmentation, so re-segmentation still flips a_on because the policy never saw boundary as a variable. Our method treats the flipped decision as a consistency violation at the stratum level and penalizes it, so the policy learns to condition commit decisions on prefix information rather than boundary cues. We expect SimulPL to show high C_s in domain-shift strata despite good latency alignment, and our method to reduce C_s there while preserving its latency-preference gains.

**vs. Confucius4-T3PO** — On a langpair-shift stratum, the T3PO policy explores quality–latency trade-offs via Pareto ranks but has no signal distinguishing legitimate latency adaptation from boundary-artifact dependence, so re-segmentation disagreements persist and are absorbed into the trajectory ranking. Our method's matched-state comparison against the external oracle separates the two, and the stratum hinge suppresses only the artifact-driven component. We expect T3PO to match us on quality–latency frontiers within-stratum but to show higher C_s on langpair-shift strata, with our advantage concentrated where re-segmentation changes achievable latency.

### What would falsify this idea

If C_s drops uniformly across all strata—including those already below tau at baseline—rather than concentrating in the flagged high-shift strata, the metric is not detecting the predicted boundary-artifact dependence and the central claim fails. Likewise, if the hinge-penalty ablation matches full SCoPE on C_s, the enforcement mechanism is not what produces the effect; and if the oracle-vs-self-referential ablation shows no C_s difference, the external oracle is not what makes the metric attributable to supervision-to-policy inconsistency.

## References

1. Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization
