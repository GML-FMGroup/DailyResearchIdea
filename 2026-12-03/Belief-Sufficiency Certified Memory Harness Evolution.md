# Belief-Sufficiency Certified Memory Harness Evolution

## Motivation

Across the memory-augmented RL tree, methods such as MemRSI (and Stable Hadamard Memory, memory traces) treat a fixed-form memory object — a structured Memory Bank, a Hadamard-calibrated cell, an exponential moving average — as a sufficient statistic for history, without any identifiability condition tying the memory state to the latent belief state that actually governs optimal behavior. MemRSI's recursive harness evolution inherits this gap structurally: its revision-acceptance rule is 'improve memory utility on held-out conversations,' a quantity computed entirely inside the bank, so a revision can raise intra-bank retrieval utility while the memory-to-belief map drifts and belief sufficiency silently degrades. The root cause is that the acceptance criterion and the object it certifies live on the same surface (the bank), so the certificate cannot detect failures that the bank's own utility metric is blind to.

## Key Insight

A harness revision is only accepted when it increases the held-out predictive log-likelihood of an exogenous latent-belief model whose inputs are the bank's own retrieved memory state, which makes the bank's sufficiency for the belief state an auditable, revision-by-revision invariant rather than an assumption.

## Method

**What it is.** We introduce BSC-Mem (Belief-Sufficiency Certified Memory harness). It augments MemRSI's Memory Bank with an exogenous latent-belief model `q_phi(b_t | m_t)` that maps a retrieved memory state `m_t` to a distribution over a latent belief `b_t` (the agent's posterior over task-relevant hidden state), and replaces MemRSI's 'accept revision if memory utility improves' rule with a two-gate rule: a revision is kept only if (i) memory utility on the held-out split does not decrease by more than `delta_util = 0.01`, AND (ii) the held-out belief-sufficiency score `S_belief = E[log q_phi(b_t | m_t)] - lambda * Cal(q_phi)` (with `lambda = 0.5`) strictly increases. Inputs: trajectories `tau`, bank state, candidate harness revision `r`. Outputs: accepted/rejected revision and an updated bank.

**Load-bearing assumption (stated explicitly).** The certificate is valid only under Assumption A: the contrastive target `b_t` produced by the frozen encoder is a sufficient statistic for optimal action, i.e. `pi*(a | h_t) = pi*(a | b_t)`, and the InfoNCE negatives used to train that encoder are sampled uniformly across the full episode horizon (not temporally adjacent to the anchor). Under A, increasing held-out `log q_phi(b_t | m_t)` implies `m_t` retains the information needed for optimal control. Failure mode F: if negatives are temporally adjacent, `b_t` encodes recency rather than belief, and `S_belief` tracks the bank's ability to predict recent-timestamp features rather than its belief sufficiency. We therefore report, alongside every certificate, the mean negative-sampling distance `d_neg` (in timesteps between anchor and sampled negatives) and the Pearson correlation between `d_neg` and `delta_S` across proposed revisions; a near-zero or negative correlation is direct evidence that F is active and the certificate is not measuring belief sufficiency.

**How it works.**

```pseudocode
# Phase 1: exogenous belief model training (frozen during harness evolution)
# Encoder: 2-layer MLP, hidden=256, GeLU, output dim d_b=64; InfoNCE temperature tau=0.07
# Negative sampling: uniform over full episode horizon, d_neg ~ U[1, T_episode]
for epoch in range(E_belief=20):
    for (o_{1:t}, a_{1:t}) in held_out_trajectories:
        b_t ~ q_phi(b_t | m_t)              # m_t = bank.retrieve(o_{1:t}, a_{1:t})
        loss = -log q_phi(b_t | m_t) + beta * KL(q_phi(b_t|m_t) || p_prior(b_t))   # beta=0.1
        update phi by Adam(lr=3e-4)

# Phase 2: recursive harness evolution with dual gate
for round in range(R=8):
    failures = manager.diagnose(held_out_trajectories)      # MemRSI self-diagnosis
    r = manager.propose_revision(failures)                  # harness edit
    bank_r = bank.apply(r)
    util_r  = bank_utility(bank_r, held_out_trajectories)   # MemRSI's original metric
    S_r     = belief_sufficiency(bank_r, held_out_trajectories, q_phi)  # Eq. below
    S_old   = belief_sufficiency(bank,   held_out_trajectories, q_phi)
    if util_r >= util_old - delta_util and S_r > S_old:
        bank = bank_r; log_certificate(r, S_r, util_r, d_neg)   # accept + write certificate
    else:
        reject(r)                                           # belief sufficiency not improved

# belief_sufficiency(bank, D, q_phi):
#   for each tau in D:
#       m_t = bank.retrieve(tau)        # retrieved memory state at each step
#       b_t = q_phi.encode(tau)         # frozen belief target from a contrastive encoder
#       ll  += log q_phi(b_t | m_t)
#   Cal = ECE(q_phi, D) over K=15 bins
#   return ll/|D| - lambda * Cal
```

**Why this design.** We chose an *exogenous, frozen* belief model `q_phi` trained on held-out trajectories rather than co-training it with the bank because a co-trained model would absorb the bank's own inductive biases and the certificate would become circular (`q_phi` would learn to predict whatever the bank happens to store); the cost we accept is that `q_phi` cannot adapt to a genuinely better bank, so the certificate is conservative and may reject revisions that would be beneficial under a matched belief model. We chose a *two-gate* acceptance rule (utility floor plus belief-sufficiency increase) over MemRSI's single utility gate because a single gate is exactly the structure that lets a revision improve intra-bank utility while drifting the memory-to-belief map; the cost is that some utility-improving revisions are rejected, slowing the evolution loop. We chose *held-out predictive log-likelihood plus calibration error* as the sufficiency score rather than a KL-to-prior term alone because log-likelihood alone rewards memorization of the held-out set (a bank that stores raw trajectories scores high), whereas the ECE term penalizes overconfident belief predictions; the cost is an extra hyperparameter `lambda` that must be tuned per benchmark. We chose a *contrastive belief encoder* (InfoNCE over temporally shuffled negatives) as the target `b_t` rather than a variational posterior, because the contrastive target is identifiable from observations without a generative model of the environment, which MemRSI does not provide; the cost is that `b_t` is a lower-dimensional proxy for the true belief and the certificate inherits its blind spots. A domain expert would not describe this as 'MemRSI + a probe': MemRSI's acceptance rule is a single scalar computed inside the bank, whereas BSC-Mem's acceptance rule is a *joint* constraint whose second term is computed by a model that never sees the bank's utility signal, so the certificate is structurally adversarial to the bank's own metric — a property no single-gate variant of MemRSI can produce.

**Why it measures what we claim.** The quantity `S_belief = E[log q_phi(b_t|m_t)] - lambda*ECE` measures *belief sufficiency of the memory state* because the assumption is that `q_phi`'s contrastive target `b_t` is a sufficient statistic for optimal action (i.e., `pi*(a|h_t) = pi*(a|b_t)`), so high held-out log-likelihood of `b_t` from `m_t` implies `m_t` retains the information needed for optimal control; this assumption fails when the contrastive encoder's negatives are temporally adjacent (making `b_t` encode recency rather than belief), in which case `S_belief` reflects the bank's ability to predict recent-timestamp features rather than its belief sufficiency. The quantity `delta_util` measures *non-degradation of intra-bank retrieval utility* because the assumption is that the bank's utility metric is monotone in retrieval relevance on the held-out split; this fails when the held-out split shares source documents with the training split, in which case `delta_util` reflects memorization rather than generalization. The acceptance rule `accept iff (util_r >= util_old - delta_util) AND (S_r > S_old)` measures *certified harness improvement* because the assumption is that the two gates are not perfectly correlated (i.e., there exist revisions that raise utility while lowering `S_belief`); this fails when the bank and belief model are so tightly coupled that the two gates move together, in which case the certificate adds no information beyond MemRSI's original gate — a failure mode we detect by reporting the correlation between `delta_util` and `delta_S` across revisions.

## Contribution

["A dual-gate harness-evolution algorithm (BSC-Mem) in which acceptance of a Memory Bank revision requires a strict increase in an exogenous belief-sufficiency score computed by a frozen contrastive latent-belief model, in addition to a non-degradation floor on MemRSI's original memory utility.", "A design principle — 'certify revisions against a model that never sees the bank's utility signal' — with an empirical diagnostic (the correlation between utility gain and belief-sufficiency gain across revisions) that reveals when a bank's self-reported utility is blind to belief drift.", 'An auditable per-revision certificate log (held-out log-likelihood, ECE, utility) that makes the sufficiency assumption of a memory harness inspectable rather than implicit.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multimodal long-term conversation benchmarks (MemRSI suite) | Same substrate as source; enables direct inheritance comparison |
| Primary metric | Belief-sufficiency score S_belief with utility floor | Jointly tests drift and non-degradation in one scalar |
| Baseline | MemRSI single-gate harness evolution | Tests whether dual gate adds certified drift control |
| Baseline | MemRSI with frozen q_phi but single utility gate | Isolates belief-sufficiency gate from belief model |
| Baseline | BSC-Mem with co-trained q_phi (no freezing) | Tests whether exogeneity of belief model matters |
| Ablation-of-ours | BSC-Mem without ECE calibration term (lambda=0) | Tests whether calibration penalizes memorizing banks |
| Diagnostic | Negative-sampling distance d_neg vs. delta_S correlation | Tests Assumption A (negatives span full horizon) |

### Why this setup validates the claim

The design is a falsifiable test of the central claim that a frozen, exogenous belief model acting as a second, structurally adversarial acceptance gate certifies harness revisions that a single utility gate cannot. The MemRSI single-gate baseline tests the sub-claim that utility alone permits memory-to-belief drift: if BSC-Mem's dual gate does not produce a measurable advantage on revisions where the two gates disagree, the adversarial-gate claim collapses. The frozen-q_phi-with-single-gate baseline isolates the gate structure from the belief model, so any gain attributable specifically to the two-gate rule is separated from gains from having a belief probe at all. The co-trained-q_phi baseline tests the exogeneity argument: if co-training matches or exceeds the frozen model, the circularity worry is unfounded and the design choice is unnecessary. The lambda=0 ablation tests the calibration rationale: if dropping ECE does not produce memorizing-bank revisions that pass the gate, the ECE term is doing no work. The d_neg diagnostic directly tests Assumption A: we report the Pearson correlation between mean negative-sampling distance and delta_S across proposed revisions; a near-zero or negative correlation indicates that the contrastive target encodes recency rather than belief, and in that regime S_belief is not a valid certificate. S_belief is the right primary metric because it is the quantity the acceptance rule optimizes and the quantity that should diverge from utility precisely on the revisions the claim is about; a metric that moved uniformly with utility would make the certificate uninformative by construction.

### Expected outcome and causal chain

**vs. MemRSI single-gate harness evolution** — On a case where a revision increases retrieval utility by surfacing recently stored raw episodes that boost next-turn recall, the baseline accepts it because its single scalar improves, while the memory-to-belief map drifts toward recency features. Our method instead rejects that revision because the frozen q_phi's held-out log-likelihood of the contrastive belief target drops even as utility rises, so we expect a visible divergence concentrated on revisions where delta_util and delta_S have opposite signs, with parity on revisions where they agree.

**vs. MemRSI with frozen q_phi but single utility gate** — On a case where the bank's utility metric is inflated by held-out documents overlapping training sources, the single-gate variant accepts revisions that memorize rather than generalize, and its belief-sufficiency score degrades silently because nothing gates on it. Our method instead blocks those revisions at the second gate because calibration error on the held-out split rises under overconfident memorized predictions, so we expect our advantage to concentrate on the memorization-prone subset and vanish on clean held-out splits.

**vs. BSC-Mem with co-trained q_phi** — On a case where the bank reorganizes around a genuinely better retrieval structure, the co-trained belief model absorbs the bank's inductive bias and scores the revision favorably by construction, producing an inflated certificate that cannot distinguish real belief sufficiency from bank-consistent features. Our method instead keeps q_phi frozen, so a revision that genuinely improves the memory-to-belief map still passes while a bank-consistent but belief-irrelevant revision is rejected, and we expect the co-trained variant to accept a larger fraction of revisions with lower held-out belief-sufficiency on the revisions where the two gates disagree.

**Diagnostic (Assumption A)** — Across all proposed revisions we report the Pearson correlation between mean negative-sampling distance d_neg and delta_S. Under Assumption A (negatives span the full horizon), this correlation should be near zero, indicating that delta_S is not driven by recency features. A positive correlation would indicate that revisions which increase d_neg also increase delta_S, i.e. the certificate is sensitive to negative-sampling geometry rather than belief sufficiency, and in that regime the certificate's validity is compromised.

### What would falsify this idea

If BSC-Mem's gain over the single-gate MemRSI baseline is uniform across revision subsets rather than concentrated on revisions where delta_util and delta_S have opposite signs, the adversarial-gate mechanism is not what produces the improvement and the central claim is wrong. Equivalently, if the correlation between delta_util and delta_S across proposed revisions is near one, the two gates are redundant and the certificate adds no information beyond MemRSI's original rule. Additionally, if the d_neg vs. delta_S correlation is strongly positive, Assumption A is violated and S_belief is not a valid belief-sufficiency certificate.

## References

1. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution
