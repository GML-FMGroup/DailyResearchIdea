# Hypothesis-Set Disambiguation over Map-Grounded Memory Nodes for Embodied Goal Navigation

## Motivation

Across the spatial-memory navigation tree, agents assume that once a goal is retrieved or a frontier is chosen, the target is identified; SuperNav-1.5 exemplifies this by grounding agent-maintained memory nodes in an area-segmented occupancy map and generating executable routes to 'known locations', but it never resolves the case where several map-grounded nodes are jointly consistent with the same semantic goal query under partial observation. The structural root cause is that memory nodes are treated as a retrieval index with a single best match rather than as a set of latent goal hypotheses whose identifiability must be established by acting; 3DLLM-Mem and 3D-Mem likewise fuse or retrieve past observations but provide no mechanism that drives the agent to acquire observations specifically chosen to collapse an ambiguous goal set into one node.

## Key Insight

Under partial observation, a semantic goal query induces a posterior over map-grounded memory nodes that is only reducible by observations whose predicted outcomes differ across the surviving hypotheses, so goal identifiability is an information-acquisition property of the probing trajectory rather than a property of the retrieval score.

## Method

**What it is.** HYDRA (Hypothesis-set Disambiguation with Route-Aware probing) takes as input SuperNav-1.5's area-segmented occupancy map with its map-grounded memory nodes, the current agent pose, and a semantic goal query (e.g., 'the mug near the sink'), and outputs either a single committed goal node with an executable route, or a sequence of probing viewpoints whose execution is guaranteed to reduce the candidate set. It replaces the implicit 'retrieve one node' step with an explicit hypothesis set plus a probe-selection policy.

**Load-bearing assumption (stated explicitly).** HYDRA assumes that the observation model P(o | n_i, v) — the probability of observing signature o at probe viewpoint v if node n_i is the true goal — is calibrated and discriminative, so that expected information gain under this model equals true expected information about goal identity. This assumption fails when a node's stored attributes are stale after scene change or when occlusion makes predicted visibility diverge from realized visibility; in that case D(v) reflects predicted visibility disagreement rather than true goal identifiability. We therefore replace the deterministic map-rendered signature with an empirically calibrated stochastic observation model (specified below) and validate its calibration error on held-out replays.

**How it works.**

```pseudocode
# Inputs: map M (area-segmented occupancy), nodes N = {n_1..n_K} with
#   node attributes a_i (category, area id, spatial coords, last-seen view, last-seen timestamp t_i),
#   agent pose p, goal query q, probe budget B (default 6), commit threshold tau (default 0.9)
# Calibrated observation model P(o | n_i, v) is pre-fit from logged replays (see CALIBRATION below)

1. HYPOTHESIS SET
   H = { n_i in N : semantic_match(a_i, q) >= theta_s }   # theta_s = 0.5, CLIP-text score
   if |H| == 0: return frontier-guidance(M, p, q)          # fall back to SuperNav-1.5 exploration
   if |H| == 1: return route(M, p, H[0])                    # already identifiable

2. POSTERIOR OVER NODES
   for each n_i in H:
       w_i = semantic_match(a_i, q) * exp(-lambda * d_geo(p, n_i))   # lambda = 0.05 /m
   P(n_i) = w_i / sum_j w_j

3. PROBE CANDIDATE GENERATION
   V = { v : v is a reachable viewpoint on M within radius R=8m of p,
             v is on a route toward some n_i in H, and v is not yet observed }
   prune V to at most 32 viewpoints by farthest-point sampling on (x,y,heading)

4. DISCRIMINATIVE VALUE OF EACH PROBE (expected information gain under calibrated model)
   for each v in V:
       for each n_i in H:
           # stochastic observation model: distribution over visibility flags and attribute match
           # P(o | n_i, v) = P_vis(vis | n_i, v) * P_attr(match | n_i, v, vis)
           # P_vis is a logistic function of ray-cast visibility and staleness:
           #   P_vis(vis=1 | n_i, v) = sigmoid( alpha * raycast_visible(n_i, v) - beta * (t_now - t_i) )
           #   with alpha=2.0, beta=0.01 per minute; P_attr is a categorical distribution over
           #   {match, mismatch, occluded} fit from replays (see CALIBRATION)
       # expected information gain: mutual information between observation o and hypothesis n_i
       IG(v) = H[ P(n_i) ] - E_{o ~ P(o|v)} [ H[ P(n_i | o, v) ] ]
       # where P(o|v) = sum_i P(n_i) P(o | n_i, v)
       C(v) = path_cost(M, p, v)
       score(v) = IG(v) / (C(v) + eps)

5. ACT
   if max_v score(v) < delta (default 0.02) or budget exhausted:
       return route(M, p, argmax_i P(n_i))          # commit to MAP estimate
   v* = argmax_v score(v)
   execute v*; observe o; update P via Bayes with P(o | n_i, v*) (stochastic likelihood);
   B -= 1; if max_i P(n_i) >= tau: return route(M, p, argmax_i P(n_i))
   else goto 3

# CALIBRATION (offline, before deployment)
# Fit P_vis and P_attr from logged replays of SuperNav-1.5 episodes:
#   - For each logged (node n_i, viewpoint v, realized observation o), record visibility flag and attribute match.
#   - Fit logistic regression for P_vis with features [raycast_visible, staleness_minutes, distance_to_node].
#   - Fit categorical distribution for P_attr conditioned on visibility flag.
#   - Report calibration error (ECE) on held-out 20% of replays; require ECE < 0.05.
#   - Staleness term inflates predictive variance for nodes not recently re-observed.
```

**Why this design.** We chose an explicit finite hypothesis set over a continuous semantic embedding because SuperNav-1.5 already commits each memory node to a discrete map location, so the ambiguity is over a known finite set and a particle-style posterior is exact rather than approximate, accepting the cost that nodes never revisited after map drift must be pruned. We chose a route-aware probe score IG(v)/(C(v)+eps) over pure information gain because probing detours are only worth their path cost when they lie on or near a route to a surviving node, accepting the cost that some high-information but off-route probes are never selected. We chose a MAP-commit fallback with threshold tau over indefinite probing because real deployments have a finite budget and an unresolvable goal must still yield a route, accepting the cost that early commitment can be wrong when the true node was pruned. We replaced the deterministic map-rendered signature with a calibrated stochastic observation model P(o | n_i, v) because the map ray-cast signature is not a faithful predictor of camera observations under occlusion, clutter, or scene change; the calibrated model makes D(v) a genuine expected-information quantity rather than a geometric proxy, accepting the cost that calibration requires logged replays and may not transfer perfectly to new scenes. A domain expert would not describe this as frontier exploration or as 3D-Mem-style frontier snapshots: those select viewpoints to maximize coverage of unexplored space, whereas HYDRA selects viewpoints whose predicted observations are maximally inconsistent across already-mapped candidate nodes — the probe's value is defined by disagreement among hypotheses over known locations, not by novelty of unknown space.

**Why it measures what we claim.** The quantity IG(v) measures the expected discriminative value of a probe because we assume the calibrated observation model P(o | n_i, v) is a faithful predictor of what the agent will observe if node n_i is the goal; this assumption fails when a node's stored attributes are stale after scene change or when occlusion makes predicted visibility diverge from realized visibility, in which case IG(v) reflects predicted visibility disagreement rather than true goal identifiability. The posterior P(n_i) measures the agent's belief that node n_i satisfies the query because we assume the CLIP-text semantic score and geometric prior are conditionally independent given the true node; this assumption fails when the query contains spatial relations already encoded in the geometric prior, in which case P double-counts location evidence. The commit threshold tau measures identifiability because we assume the observation model's visibility flags are calibrated (ECE < 0.05); this assumption fails under occlusion, in which case tau is reached on the basis of missing rather than confirming evidence.

## Contribution

(1) HYDRA, a hypothesis-set disambiguation layer over map-grounded memory nodes that converts goal retrieval into an explicit finite posterior plus a route-aware discriminative-probe policy with a MAP-commit fallback. (2) The design principle that probe value in spatial-memory navigation is disagreement among already-mapped goal hypotheses rather than novelty of unmapped space, giving a route-cost-normalized criterion that distinguishes disambiguation from exploration. (3) A budgeted commit rule that guarantees termination with an executable route even when the hypothesis set cannot be fully resolved.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SuperNav-1.5 multi-session object-goal scenes | Matches the memory-node map HYDRA consumes. |
| Primary metric | Success rate at fixed probe budget B=6 | Directly measures identifiability per unit of exploration cost. |
| Baseline | SuperNav-1.5 direct node retrieval | Tests whether explicit hypothesis disambiguation beats implicit retrieval. |
| Baseline | 3D-Mem frontier-snapshot exploration | Tests whether hypothesis-disagreement probing beats coverage probing. |
| Baseline | ImagineNav best-view imagination | Tests whether mapped-node disagreement beats mapless view selection. |
| Ablation-of-ours | HYDRA with IG(v) replaced by pure information gain (no route cost) | Isolates the route-aware discriminative score. |
| Ablation-of-ours | HYDRA with deterministic map-rendered signature (no calibration) | Tests whether calibrated observation model is necessary. |
| Diagnostic | Empirical frequency of multi-match queries (|H|>1) | Quantifies prevalence of ambiguity in benchmark. |
| Calibration metric | Expected calibration error (ECE) of P(o|n_i,v) on held-out replays | Validates load-bearing observation model. |

### Why this setup validates the claim

The central claim is that when a semantic goal query matches multiple map-grounded memory nodes, selecting probes by expected information gain under a calibrated observation model yields a committed goal more reliably per unit of travel than either committing immediately or exploring for coverage. SuperNav-1.5 direct retrieval tests the first sub-claim: if implicit single-node retrieval already resolves ambiguity as well as HYDRA, the hypothesis-set machinery adds nothing. 3D-Mem frontier exploration tests the second: if coverage-driven viewpoint selection matches disagreement-driven selection on success rate at equal budget, then the distinction between probing known candidates and probing unknown space is not the causal lever. ImagineNav tests whether the effect requires a persistent map at all. The pure-information-gain ablation (no route cost) keeps the hypothesis set and posterior but drops route-awareness, so any gap between it and full HYDRA isolates the IG(v)/(C(v)+eps) design choice rather than the disambiguation framing. The deterministic-signature ablation keeps the hypothesis set and route cost but replaces the calibrated model with the original map ray-cast signature, so any gap isolates the calibration contribution. The multi-match frequency diagnostic quantifies how often |H|>1, establishing the problem's real prevalence; if this fraction is small, we report it and note that gains are concentrated on the ambiguous subset. Success rate at a fixed probe budget is the right metric because it forces every method to pay the same exploration cost, so gains cannot come from simply probing or wandering longer; a method that resolves the same goals with fewer detours wins. Calibration ECE on held-out replays validates the load-bearing assumption that P(o|n_i,v) is a faithful predictor.

### Expected outcome and causal chain

**vs. SuperNav-1.5 direct node retrieval** — On a case where the query 'the mug near the sink' matches three mug nodes across two areas, direct retrieval commits to the highest-scoring node and routes there because it has no representation of remaining ambiguity. If that node is the wrong mug, the episode ends in failure after a full traversal. Our method instead holds all three nodes as a posterior, probes a viewpoint where the three predict different visibility signatures under the calibrated model, and collapses the set before committing. We expect a noticeable success-rate gap concentrated on multi-match queries, with near-parity on queries with a single semantic match.

**vs. 3D-Mem frontier-snapshot exploration** — On a case where the true goal node is already mapped but sits in a cluttered area, frontier exploration spends its budget on frontier snapshots toward unexplored space because its value function rewards novelty, not candidate discrimination. The agent may never revisit the mapped region containing the goal. Our method scores probes by expected information gain among known candidate nodes, so it selects a viewpoint that separates the candidates even though that viewpoint reveals no new area. We expect a gap on episodes where the goal is already in memory but ambiguous, and parity where the goal is genuinely unmapped and frontier guidance is correct.

**vs. ImagineNav best-view imagination** — On a case where two candidate mugs are in adjacent rooms and the mapless VLM imagines views without a persistent node inventory, it selects a best view by semantic plausibility and can oscillate between rooms because it cannot represent that both remain candidates. Our method's posterior over discrete nodes makes the candidate set explicit and monotonically shrinks under probing. We expect higher success on multi-room ambiguous goals and comparable performance on single-room goals, where mapless imagination is already sufficient.

**vs. HYDRA with pure information gain (no route cost)** — This ablation keeps the calibrated observation model and hypothesis set but scores probes by IG(v) alone, ignoring path cost. It will select high-information probes that are far off-route, spending budget on detours. We expect full HYDRA to outperform on success rate at fixed budget, with the gap largest when candidate nodes are spread across distant areas.

**vs. HYDRA with deterministic map-rendered signature (no calibration)** — This ablation replaces the calibrated P(o|n_i,v) with the original deterministic ray-cast signature. Under occlusion or stale attributes, the deterministic signature mispredicts visibility, so D(v) selects uninformative probes. We expect full HYDRA to outperform, with the gap concentrated on episodes with occluded or stale nodes, and we expect the deterministic variant's calibration ECE to exceed 0.05 while the calibrated model achieves ECE < 0.05.

### What would falsify this idea

If HYDRA's gain over direct retrieval, over the pure-information-gain ablation, and over the deterministic-signature ablation is uniform across all query types rather than concentrated on multi-match queries where the candidate set exceeds one and on episodes with occluded or stale nodes, then the hypothesis-disambiguation, route-aware scoring, and calibrated observation model are not the cause of any improvement, and the central claim is wrong.

## References

1. SuperNav-1.5: Structured Spatial Memory For Agentic Navigation Systems
