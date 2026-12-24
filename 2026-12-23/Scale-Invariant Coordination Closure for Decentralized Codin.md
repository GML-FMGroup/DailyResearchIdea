# Scale-Invariant Coordination Closure for Decentralized Coding Swarms

## Motivation

Existing decentralized coding-swarm studies, notably Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?, evaluate verification, competing file versions, and winning-version adoption only for swarms of up to eight agents with a fixed model set, so the field treats coordination closure as a within-regime phenomenon rather than a property that must survive scaling. The root cause is structural: quorum and convergence thresholds are defined in absolute agent counts, so enlarging the swarm changes both the denominator and the effective influence of heterogeneous workers, and task-headroom-dependent metrics confound coordination quality with how much improvement the task permits. As a result, we cannot tell whether observed closure is a coordination invariant or an artifact of small, homogeneous swarms.

## Key Insight

Coordination closure is a fixed point of a size-normalized acceptance quotient rather than a raw quorum, so the same closure event is identified at every swarm size and heterogeneity level without relying on absolute agent counts or task headroom.

## Method

## SCI-C (Scale-Invariant Coordination Closure)

**(A) What it is.** SCI-C is a coordination-closure test and control mechanism for decentralized coding swarms. Its inputs are a swarm of N coding agents with heterogeneous model identities, a shared workspace containing competing file versions, per-agent verification reports, and a task-level reward signal; its outputs are a bounded set of verified winning versions, a binary closure decision per task, and a measured closure quotient Q_t that is comparable across swarm sizes and model mixes.

**Load-bearing assumption (stated explicitly).** SCI-C's comparability claim rests on one assumption: that the verifier subset drawn at each round is a low-variance, model-identity-balanced sample of the swarm's verification behavior, so that the quorum score q_v reflects agreement rather than which model identities the draw happened to contain. This assumption is not free — the motivating study reports that swarm organization matters more than communication richness and that stronger workers leave less for peers, i.e. verification outcomes are correlated with agent identity and role rather than exchangeable. SCI-C therefore makes the assumption testable rather than implicit: the draw is stratified by model identity, per-identity variance is reported, and the closure decision requires the dominance gap to exceed a bootstrap interval computed over the stratified sample. The assumption fails when (i) verifier selection is correlated with model identity in a way stratification cannot balance (e.g. a single identity holds a majority of agents and its verifiers are systematically more permissive), or (ii) q_max is near zero so the normalization floor delta dominates. In case (i) q_v reflects model-mix composition; in case (ii) Q_t reflects the floor. Both are diagnosed by the checks in step 6.

**(B) How it works.**

```pseudocode
INPUT: N agents, model heterogeneity H (list of model identities, with counts n_h for h in H),
       workspace W of competing file versions, task reward R
PARAMETERS: rho = 0.25 (participation cap), tau = 0.10 (closure tolerance),
            delta = 0.05 (normalization floor), T_max = 3 rounds,
            B = 200 (bootstrap resamples), alpha = 0.05 (CI level)

0. EFFECTIVE MODEL DIVERSITY
   H_eff = number of distinct model identities in H with n_h >= 1
   // k_t is a function of effective model diversity, not raw N, so the
   // floor-of-2 collapse is not silently treated as scale invariance.

1. PARTICIPATION CAP (bounded, stratified verification)
   k_t = max(2 * H_eff, ceil(rho * N))
   // allocate k_t across model identities in proportion to H:
   //   k_h = max(1, round(k_t * n_h / N)) for each h in H, then
   //   adjust by +/-1 so that sum_h k_h == k_t (largest-remainder rounding).
   // within each identity h, select k_h agents by deterministic hash of
   // (version_id, round, agent_id); this is a stratified draw, not a
   // single hash over all agents.
   V_t = union_h select_k_agents(agents_of_identity_h, k_h, seed=hash(version_id, round))
   // report per-identity variance of verification outcomes for diagnostics

2. SIZE-NORMALIZED QUORUM
   for each candidate version v in W:
       q_v = |{a in V_t : verify(a, v) == PASS}| / k_t
       // q_v in [0,1], invariant to N because denominator is k_t
       // and k_t is stratified over model identities

3. CONVERGENCE INVARIANT (closure quotient)
   q_max = max_v q_v
   q_bar = mean_v q_v
   Q_t = (q_max - q_bar) / (q_max + delta)
   // Q_t in [0,1); large Q_t means one version dominates
   // normalized by its own quorum, not by raw counts
   // bootstrap the dominance gap over the stratified sample:
   //   for b in 1..B: resample k_h verifiers within each identity h,
   //                  recompute q_v^(b), q_max^(b), q_bar^(b)
   //   gap_lo = 2.5th percentile of (q_max^(b) - q_bar^(b))
   //   gap_hi = 97.5th percentile of (q_max^(b) - q_bar^(b))
   // closure requires the observed gap to exceed gap_lo (i.e. the
   // dominance is not attributable to sampling noise)

4. BUILD-ON-WINNING-VERSION SELECTION
   if Q_t >= 1 - tau and q_max >= 1 - tau and (q_max - q_bar) > gap_lo:
       v* = argmax_v q_v
       promote(v*)  // agents build on v* in next round
   else if round < T_max:
       // bounded re-verification with a fresh stratified draw
       round += 1; goto 1
   else:
       v* = argmax_v q_v  // closure declared with residual Q_t

5. CLOSURE DECISION
   closed = (Q_t >= 1 - tau) and (q_max >= 1 - tau) and (q_max - q_bar) > gap_lo
   return v*, closed, Q_t

6. ASSUMPTION DIAGNOSTICS (reported alongside every closure decision)
   // (a) exchangeability check: per-identity pass rates p_h; report
   //     max_h |p_h - q_v| and the between-identity variance of p_h.
   //     If between-identity variance exceeds within-identity variance
   //     by a factor > 2, flag the draw as identity-correlated.
   // (b) non-degeneracy check: report q_max / delta. If q_max < 2*delta,
   //     flag Q_t as floor-dominated and report the raw gap instead.
   // (c) floor check: report whether k_t == 2*H_eff (floor active) or
   //     k_t == ceil(rho*N) (fraction active), so that the small-N regime
   //     is labeled rather than pooled with the scale-invariant regime.
```

**(C) Why this design.** We chose a fixed fractional participation cap rho over all-agent verification because all-agent verification makes quorum size grow with N and reintroduces the absolute-count dependence that motivated the problem, accepting the cost that a small random subset may miss a rare failing version. We chose a normalized dispersion quotient Q_t over raw vote counts because raw counts change meaning as N grows and confound coordination quality with swarm size, accepting the cost that Q_t is undefined when q_max is near zero, which we handle with the normalization floor delta. We chose deterministic hash-based verifier selection over agent self-nomination because self-nomination lets strong or verbose agents dominate verification and breaks heterogeneity invariance, accepting the cost that selection is not adaptive to agent expertise. We chose a bounded three-round re-verification loop over open-ended iteration because unbounded rounds let closure be achieved by brute-force convergence rather than coordination, accepting the cost that some tasks are declared unclosed with residual Q_t. We chose a stratified draw over model identities and a bootstrap dominance test over a single hash draw because the motivating study reports that verification outcomes are correlated with agent identity and role, so an unstratified fixed-fraction sample has variance that does not shrink with N and its composition drifts with the model mix; the cost is a slightly larger verification budget (k_t >= 2*H_eff) and a per-round bootstrap of B=200 resamples, which is negligible relative to agent inference cost. A domain expert would not describe SCI-C as a variant of AgentNet or AOP: those systems change the coordination topology or planning decomposition, whereas SCI-C leaves the topology fixed and changes only the closure criterion, making the criterion itself the object of study and the quantity compared across swarm sizes.

**(D) Why it measures what we claim.** The participation cap k_t measures bounded verification because selecting exactly rho*N agents (with a floor of 2*H_eff) makes the verification budget a fixed fraction of the swarm rather than an absolute count; this assumption fails when N is small enough that ceil(rho*N) collapses to the floor, in which case k_t reflects a minimum viable quorum rather than a scale-invariant budget, which is why step 6(c) labels the floor-active regime rather than pooling it. The normalized quorum q_v measures size-invariant agreement because dividing passing verifiers by k_t removes N from the denominator; this assumption fails when verifier selection is correlated with model identity, in which case q_v reflects model-mix composition rather than agreement, which is why the draw is stratified by identity and step 6(a) reports between-identity variance. The closure quotient Q_t measures coordination closure because normalizing quorum dispersion by q_max makes the dominance of a winning version comparable across swarm sizes and headroom levels; this assumption fails when q_max is near zero and delta dominates, in which case Q_t reflects the floor rather than genuine convergence, which is why step 6(b) flags q_max < 2*delta. The closure decision closed measures task-level convergence because it requires high normalized quorum, low normalized dispersion, and a dominance gap that exceeds the bootstrap lower bound; this assumption fails when all agents agree on a wrong version, in which case closed reflects consensus rather than correctness, which is why closure is reported alongside task reward R rather than replacing it.

## Contribution

(1) SCI-C, a scale-invariant coordination-closure test and control mechanism combining a bounded-participation verification policy, a size-normalized quorum, and a normalized convergence quotient that yields a swarm-size-comparable closure decision. (2) A design principle that coordination closure should be operationalized as a fixed point of a normalized acceptance quotient rather than an absolute quorum, enabling comparison of closure across swarm sizes and model heterogeneity without task-headroom confounds. (3) A measurement protocol reporting closure quotient Q_t alongside task reward across swarm sizes beyond eight agents and mixed frontier/open-weight model sets.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Coding-swarm benchmark suite (five benchmarks, two harnesses) | Matches decentralized coding swarm setting with peer verification |
| Primary metric | Closure quotient Q_t with task reward R | Detects size-invariant closure, not just raw consensus |
| Baseline | Centralized multi-agent pipeline | Tests whether closure criterion beats centralized coordination |
| Baseline | AgentNet-style decentralized coordination | Tests whether topology change alone explains gains |
| Baseline | All-agent verification swarm | Tests whether participation cap removes size dependence |
| Ablation-of-ours | SCI-C without participation cap | Isolates scale-invariance claim from closure criterion |
| Ablation-of-ours | SCI-C without stratification (single hash draw) | Isolates the exchangeability assumption from the quotient |
| Diagnostic | Per-identity pass-rate variance and q_max/delta ratio | Tests the load-bearing exchangeability and non-degeneracy assumptions |
| Calibration | Null-model simulation: random verification outcomes, N in {4, 8, 16, 32}, 500 trials | Checks Q_t invariance to N under exchangeable verification |
| Compute budget | Pilot: N up to 32 on one benchmark; full sweep: 5 benchmarks x 4 swarm sizes x 3 model mixes | Demonstrates tractability within timeline |

### Why this setup validates the claim

The central claim is that a size-normalized closure criterion, not coordination topology, is what makes agreement comparable across swarm sizes and model mixes. The centralized pipeline baseline tests whether SCI-C's advantage comes from decentralization itself; the AgentNet-style baseline tests whether changing connectivity could produce the same gain; the all-agent verification baseline tests whether the fixed fractional participation cap is what removes absolute-count dependence. The ablation removes only the cap, so any gap between SCI-C and the ablation is attributable to scale-invariance rather than to the quotient or the closure rule. The second ablation removes only the stratification, so any gap between SCI-C and that ablation is attributable to the exchangeability assumption rather than to the quotient. Q_t is the right primary metric because it is explicitly normalized by q_max and by k_t, so it should remain stable as N grows, whereas raw vote counts and reward alone would confound coordination quality with swarm size. Task reward R is reported alongside Q_t so that consensus on a wrong version cannot masquerade as success. The null-model calibration is the direct test of the load-bearing assumption: under random, exchangeable verification outcomes, Q_t should be flat in N; if it drifts, the invariance claim is an artifact of the normalization rather than of coordination. The per-identity variance and q_max/delta diagnostics make the two failure modes of the assumption observable rather than hidden.

### Expected outcome and causal chain

**vs. Centralized multi-agent pipeline** — On a case where N grows and a single orchestrator must aggregate verification reports from many heterogeneous agents, the centralized baseline produces a quorum that scales with absolute agent count, so its agreement signal shifts with N and its closure decision becomes unstable across swarm sizes. Our method instead fixes k_t = max(2*H_eff, ceil(rho*N)) and normalizes quorum by k_t, so Q_t stays comparable as N changes; we expect SCI-C to show a stable Q_t across N with a noticeable gap against the centralized baseline on larger swarms, while both remain close on small N where the floor of 2*H_eff dominates.

**vs. AgentNet-style decentralized coordination** — On a case where agents dynamically reroute tasks and specialize without a central orchestrator, the AgentNet-style baseline produces high connectivity and emergent specialization but has no explicit closure criterion, so it can report agreement while competing file versions remain unresolved. Our method instead leaves topology fixed and applies the closure quotient and tolerance test, so it declares closure only when q_max and Q_t clear the threshold and the dominance gap exceeds the bootstrap lower bound; we expect SCI-C to show a sharper separation between closed and unclosed tasks and a higher task reward on tasks where the baseline's consensus is premature, with parity on tasks where the baseline already converges cleanly.

**vs. All-agent verification swarm** — On a case where N is large and every agent verifies every candidate version, the all-agent baseline produces a quorum whose absolute count grows with N, so its dispersion and dominance measures change meaning with swarm size and its closure behavior is not comparable across N. Our method instead caps verification at k_t and normalizes by k_t, so Q_t is invariant to N; we expect SCI-C to show a flat Q_t-versus-N curve while the all-agent baseline drifts, with the gap concentrated at larger N and parity at small N where k_t collapses to the floor of 2*H_eff.

**vs. SCI-C without stratification (ablation)** — On a case where model identities are imbalanced and verification outcomes are correlated with identity, the unstratified ablation draws a single hash subset whose composition drifts with the model mix, so its q_v and Q_t reflect which models were drawn rather than agreement. Our method instead allocates k_t across identities in proportion to H and reports per-identity variance; we expect SCI-C to show lower between-identity variance in q_v and a smaller Q_t spread across model mixes than the ablation, with parity when the swarm is homogeneous.

### What would falsify this idea

If SCI-C's advantage over the all-agent verification baseline is uniform across all swarm sizes rather than concentrated at larger N where absolute-count dependence should bite, or if Q_t drifts with N just as the baselines do, then the scale-invariance claim is wrong. If the ablation without the participation cap matches SCI-C on Q_t stability and task reward, the claimed mechanism is not the source of the effect; if the null-model calibration shows Q_t drifting with N under random verification, or if the per-identity variance diagnostic flags identity-correlated draws on the majority of tasks, then the exchangeability assumption underlying the comparability claim is false.

## References

1. Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?
