# Provenance-Gated Code Actions: Executable Grounding Invariants for Video QA Agents

## Motivation

Code-as-Action video agents such as VideoPkg/CAVH (arxiv:2612.06392) enforce evidence grounding only by filtering teacher trajectories after the fact, so nothing at inference time constrains whether the visual evidence returned to the agent actually derives from the code that was executed. Structurally, the harness mediates execution but discards the dependency chain between helper calls and the returned observations, making grounding a data-curation property rather than a runtime invariant; this is the same meta-level gap visible across video-QA work that localizes evidence post-hoc (VITED, arxiv:2503.12855) or evaluates grounding only at benchmark level (CG-Bench, venue:iclr:2025:f69a291a29e7). The root cause is that the code-action interface has no representation of provenance, so any claim of 'this frame supports this answer' is unverifiable per execution.

## Key Insight

If every helper call is forced to emit a machine-checkable provenance record carrying source span and intermediate-operation lineage, then evidence grounding becomes a decidable predicate over the execution trace — an invariant the harness can enforce before returning observations — rather than a statistical property of filtered trajectories.

## Method

**What it is** — PROV-CAVH (Provenance-Gated Code-as-Action Video Harness) is a drop-in extension of CAVH that intercepts every VideoPkg helper call, records a provenance node (source video span, operation type, parameters, parent node IDs), and admits an observation to the agent only if a grounding check over the node's lineage succeeds. Inputs: agent Python code, video/perception services, task state. Outputs: either a grounded observation bundle annotated with provenance, or a structured grounding violation returned to the agent as feedback.

**How it works**

```pseudocode
# Wrapper installed by CAVH around every VideoPkg helper
function PROV_CALL(helper, args, ctx):
    out, meta = helper(args)                       # meta: frames touched, timestamps
    node = Node(
        id = next_id(),
        helper = helper.name,
        params = args,
        src_span = meta.span,                       # [t_start, t_end] in source video
        read_indices = meta.read_indices,           # exact frame indices actually read (list of ints)
        parents = ctx.active_nodes,                 # lineage of intermediate ops
        output_handle = out)
    ctx.trace.append(node)
    return out, node

# Grounding check run before any observation leaves the harness
function GROUND_CHECK(node, claim):
    # claim = (frame_handle, asserted_src_span, asserted_frame_idx)
    lineage = transitive_closure(node.parents) + [node]
    # 1. Span reachability: does any lineage node's read_indices cover claim.asserted_frame_idx?
    if not any(claim.asserted_frame_idx in n.read_indices for n in lineage):
        return Violation("SPAN_UNREACHABLE", node.id)
    # 2. Frame attribution: re-decode the frame independently from the
    #    ORIGINAL video at claim.asserted_frame_idx and compare to the returned handle.
    ref = decode(original_video, frame_index=claim.asserted_frame_idx)
    if not frame_consistent(ref, claim.frame_handle, tau=0.98):
        return Violation("ATTRIBUTION_MISMATCH", node.id)
    # 3. Operation monotonicity: no lineage edge may drop a frame index that the
    #    child later claims (prevents silent cropping/selection that
    #    discards the cited evidence).
    for parent, child in edges(lineage):
        if not read_indices_preserved(parent.read_indices, child.read_indices, child.claimed):
            return Violation("LINEAGE_DROP", child.id)
    return Grounded(node.id, lineage, claim)

# Agent loop
while not done:
    code = agent.propose()
    trace = CAVH.execute(code, wrapper=PROV_CALL)
    obs = trace.observations()
    for (node, claim) in obs.claims:
        verdict = GROUND_CHECK(node, claim)
        if verdict is Violation:
            agent.feedback(verdict)                 # agent must repair or re-query
        else:
            agent.receive(verdict.grounded_observation)
```

**Why this design** — We chose a *wrapper-level interception* over asking the agent to self-report provenance because self-reports are unverifiable and collapse back to the post-hoc filtering that VideoPkg already does; the cost is that helpers must expose frame/timestamp metadata, which we accept by requiring a thin metadata contract on VideoPkg. We chose an *independent re-decode* for the attribution check over comparing against the helper's own returned tensor because a helper bug would otherwise be invisible to the check; the cost is one extra decode per claimed frame, which we bound by caching decoded reference frames per (video, frame_index). We chose *operation-monotonicity over lineage edges* over a global trace audit because it localizes the violation to a single edge and yields actionable repair feedback; the cost is that it cannot catch violations introduced by code paths that bypass the wrapper, which we mitigate with a harness-level static check that rejects direct calls to underlying video libraries. This is not a variant of standard retrieval-augmented tool selection (Toolformer/Gorilla/RAG): those select *which* tool to call, whereas PROV-CAVH constrains whether the *output* of an already-selected tool is admissible, via a lineage predicate that retrieval has no analogue of.

**Why it measures what we claim** — The span-reachability predicate measures *evidence grounding* because it assumes the source-span metadata reported by helpers is faithful to the frames actually read; this assumption fails when a helper silently subsamples or pads frames, in which case reachability reflects the helper's declared span rather than the true one. To make this assumption explicit and testable, we require the metadata contract to carry the exact per-frame read indices (not just a [t_start, t_end] envelope) and redefine the attribution check to re-decode at those exact indices rather than at the claimed span; additionally, we treat span-reachability as a check over the union of actual read indices, so subsampling is represented in the lineage rather than hidden behind a declared envelope. Without this, the gate cannot distinguish helper subsampling from agent misattribution. The independent re-decode consistency score measures *attribution correctness* because it assumes the original video is the sole ground truth and that any legitimate transformation is either deterministic or recorded as a lineage node; this assumption fails for stochastic augmentations, in which case the score reflects augmentation variance rather than misattribution. The lineage-drop check measures *non-lossy evidence propagation* because it assumes each edge's span relation is the only channel through which evidence can be discarded; this assumption fails when a helper performs in-frame spatial cropping that preserves the span but drops the cited region, in which case it reflects temporal preservation only and must be paired with the frame-level attribution check.

## Contribution

['PROV-CAVH, a provenance-tracking wrapper and grounding-invariant enforcement layer for Code-as-Action video agents that converts evidence grounding from a trajectory-filtering heuristic into a per-execution decidable predicate over helper-call lineage.', 'A three-part grounding check (span reachability, independent re-decode attribution consistency, lineage-drop detection) with a structured violation-feedback channel that lets the agent repair rather than silently return ungrounded observations.', 'A reusable metadata contract for VideoPkg-style helper packages that makes provenance a first-class output of every perception operation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Long-video QA with clue-localization (CG-Bench-style) | Requires cited spans, exposing attribution errors |
| Primary metric | Grounded-answer accuracy (answer + span match) | Scores correctness and evidence jointly |
| Baseline | VideoPkg CAVH (no provenance gate) | Tests whether gating adds grounding value |
| Baseline | Post-hoc answer filtering (VideoPkg-style) | Tests wrapper interception vs. filtering |
| Baseline | Self-reported provenance agent | Tests verifiability of agent-declared lineage |
| Ablation-of-ours | PROV-CAVH without independent re-decode | Isolates attribution check contribution |
| Ablation-of-ours | PROV-CAVH with declared-span provenance (no observed read-set) | Quantifies helper metadata misreporting |

### Why this setup validates the claim

The central claim is that wrapper-level provenance gating admits only evidence whose lineage actually reaches the cited source span, and that this improves grounded answering over agents that produce answers without verifiable evidence chains. A long-video clue-grounded benchmark is the right testbed because it forces the agent to localize spans and cite frames, so attribution failures become observable rather than hidden behind multiple-choice elimination. The unmodified CAVH baseline tests the base sub-claim that code-as-action alone does not enforce grounding; the post-hoc filtering baseline tests whether the gain comes specifically from interception-time admission rather than from filtering outputs after the fact; the self-reported provenance baseline tests whether verifiability, not merely the presence of provenance metadata, drives any improvement. The no-re-decode ablation isolates the attribution check from the span-reachability check, so a gain concentrated on misattribution cases rather than span-unreachable cases confirms the re-decode is doing real work. The declared-span ablation directly tests the load-bearing assumption that helper-declared metadata is faithful to the actual read-set: if PROV-CAVH with declared-span provenance performs similarly to full PROV-CAVH, then the observed read-set instrumentation is unnecessary; if it performs worse, the gap quantifies how often helpers misreport. Grounded-answer accuracy is the correct primary metric because it penalizes the exact failure mode predicted: a correct answer supported by a wrong or unreachable citation.

### Expected outcome and causal chain

**vs. VideoPkg CAVH (no provenance gate)** — On a case where the agent crops a frame from a helper that silently subsampled the video, the baseline accepts the returned frame and answers from a region that never appears in the source span it later cites, because it has no lineage predicate. Our method instead re-decodes the original video at the claimed frame index and rejects the observation as ATTRIBUTION_MISMATCH, forcing a re-query. We expect a noticeable grounded-accuracy gap concentrated on subsampling-heavy long videos, with near-parity on short clips where sampling rarely diverges.

**vs. Post-hoc answer filtering (VideoPkg-style)** — On a case where the agent chains several helpers and the final answer cites an intermediate frame whose parent span was dropped by a cropping step, the baseline filters only the final answer's evidence and misses the intermediate loss, because filtering operates after execution without edge-level lineage. Our method instead checks operation monotonicity per lineage edge and returns LINEAGE_DROP feedback at the offending edge. We expect the gain to appear on multi-step reasoning questions with longer helper chains, not on single-call perception questions.

**vs. Self-reported provenance agent** — On a case where the agent misremembers which clip a frame came from and reports a plausible but incorrect source span, the baseline accepts the self-report because it is unverifiable, collapsing to the same failure as no gating. Our method instead independently re-decodes and compares frames, so the misreport is caught. We expect a gap that grows with the number of claimed citations per answer, since self-report error compounds while re-decode error does not.

**vs. PROV-CAVH with declared-span provenance (no observed read-set)** — On a case where a helper subsamples frames but declares a wide [t_start, t_end] envelope, the declared-span variant accepts the observation because the claimed frame index falls within the envelope, even though the helper never read that frame. Our method instead uses the exact read_indices from the instrumented shim, so the claimed frame is not in the read-set and SPAN_UNREACHABLE fires. We expect the declared-span variant to show higher false-positive rates (accepting ungrounded observations) and lower grounded-answer accuracy, with the gap largest on subsampling-heavy videos.

### What would falsify this idea

If the grounded-accuracy gain over unmodified CAVH is uniform across subsampling-heavy and clean subsets, and the no-re-decode ablation matches full PROV-CAVH, then the improvement is not coming from attribution verification and the central claim is wrong. Equally falsifying: if PROV-CAVH's violations are dominated by SPAN_UNREACHABLE while ATTRIBUTION_MISMATCH is negligible, the re-decode mechanism is unmotivated.

## References

1. VideoPkg: Bringing Code-as-Action to Small Video Agents
