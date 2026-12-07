# Compositional Provenance Closure for Code-as-Action Video Agents

## Motivation

Code-as-Action video agents such as VideoPkg/CAVH let a small model chain helper calls—clip extraction, frame cropping, perception—to gather visual evidence, but the harness assumes isolated execution preserves task state and observations without tracking where each intermediate artifact came from. Structurally, every helper returns only pixels or labels, so a crop-of-a-crop or a perception call on a re-encoded clip can silently drift off the source video span, and the final answer's evidence-grounding filter (the only provenance check in VideoPkg) cannot detect this because it inspects the terminal answer, not the chain. The residual gap is therefore compositional closure: no existing mechanism guarantees that every intermediate evidence artifact remains attributable to the source span across chained operations.

## Key Insight

If every helper call is forced to emit a provenance record whose span is the composition of its parent's span with its own operation, then attribution to the source video span becomes a closure invariant checkable by set-inclusion on spans alone, independent of pixels, model confidence, or retraining.

## Method

**What it is.** We introduce **PROVE-CAVH** (Provenance-Closed Video Harness), an extension of the CAVH harness in VideoPkg in which every VideoPkg helper call returns, alongside its usual output, a *provenance record* `(artifact_id, source_span, derivation_trace, op, params)`, and the harness enforces *compositional closure*: an artifact is admissible only if its `source_span` is contained in the `source_span` of every parent artifact in its `derivation_trace`. Inputs: a video `V` with a timeline, an agent's Python program calling VideoPkg helpers, and the CAVH execution loop. Outputs: the same visual observations as CAVH plus a per-artifact provenance ledger and a closure verdict.

**Load-bearing assumption (stated explicitly).** The closure invariant is sound only if each helper's declared span rule is a sound over-approximation of the temporal support its output actually depends on—i.e., a crop's pixels depend only on its parent frame's timestamp, and a perception label depends only on its input frame's timestamp. Under this assumption, span containment is equivalent to attribution. This assumption is *not* asserted; it is measured per helper via the calibration procedure below, and any helper whose measured support exceeds its declared span is treated as `unclosed` and routed to a fallback.

**How it works.**

```pseudocode
# PROVE-CAVH: closure-checked execution of a Code-as-Action program
# Video timeline is quantized to 1 frame (fixed; no sub-frame spans).

ledger = {}                      # artifact_id -> ProvenanceRecord
root = register(V, span=[0, len(V)], trace=[], op="source")

# --- Calibration (run once per helper before agent training) ---
# For each helper h, estimate measured_support(h) by span-perturbation probes:
#   for each probe window w of length L (L in {1, 4, 16, 64} frames):
#     run h on w, then mask/truncate frames outside w and re-run h;
#     record the smallest interval [a,b] such that output changes when
#     any frame in [a,b] is masked (binary search over frame indices).
#   measured_support(h) = union of [a,b] over all probes, with tolerance = 1 frame.
# Store measured_support(h) in SPAN_RULES[h].measured.

SPAN_RULES = {
  "extract_clip": {"declared": lambda args: args.window, "measured": None},
  "crop_frame":   {"declared": lambda args, parents: parents[0], "measured": None},
  "perceive":     {"declared": lambda args, parents: parents[0], "measured": None},
  "concat":       {"declared": lambda args, parents: hull(parents), "measured": None},
}

def call_helper(h, args, parent_ids):
    # parent_ids = artifacts the agent's code actually reads (tracked by CAVH)
    out = h.execute(args)                      # unchanged VideoPkg helper
    span = compose_span(h, args, [ledger[p].source_span for p in parent_ids])
    rec = ProvenanceRecord(
        artifact_id = new_id(),
        source_span = span,
        derivation_trace = parent_ids + [h.name],
        op = h.name, params = h.params(args))
    ledger[rec.artifact_id] = rec
    return out, rec.artifact_id

def compose_span(h, args, parent_spans):
    # each helper declares a span rule once (see table); composition is set-op
    rule = SPAN_RULES[h.name]
    declared = rule["declared"](args, parent_spans)
    measured = rule["measured"]
    if measured is not None and not (declared ⊆ measured):
        # helper is 'unclosed': its measured support exceeds declared span
        # fallback: widen span to measured support (or reject if measured is None)
        return measured
    return declared

def closure_ok(artifact_id):
    rec = ledger[artifact_id]
    parents = [ledger[p] for p in rec.derivation_trace if p in ledger]
    return all(rec.source_span ⊆ p.source_span for p in parents)

# CAVH main loop (only change: gate before returning observations)
for step in program:
    out, aid = call_helper(step.h, step.args, step.parent_ids)
    if not closure_ok(aid):
        return Feedback("provenance violation", offending=aid,
                        span=ledger[aid].source_span,
                        parent_spans=[ledger[p].source_span for p in step.parent_ids])
    observations.append(out)
return Answer(observations, ledger)
```

Helper span rules (fixed at design time, one per helper, declared in a `SPAN_RULES` table): `extract_clip` returns the requested absolute window; `crop_frame` and `perceive` inherit the parent span unchanged because cropping and perception do not move in time; `concat` returns the convex hull of parent spans. The 1-frame quantization tolerance is the only hyperparameter (fixed, not tuned). **Calibration procedure:** for each helper, run span-perturbation probes on a calibration set of 512 video clips (drawn from the training split of the evaluation dataset), masking/truncating frames outside the declared span and measuring output change via binary search over frame indices; the measured support interval is stored in `SPAN_RULES[h].measured`. Any helper whose measured support exceeds its declared span is marked `unclosed` and its span is widened to the measured support (fallback) rather than rejected, preserving the closure invariant while grounding it in measured support.

**Why this design.** We chose *span set-inclusion* over a learned attribution head because span containment is a decidable relation on a 1-D timeline, whereas a learned head would have to infer attribution from pixels and would inherit the same black-box unreliability that VideoPkg's terminal evidence-grounding filter already exhibits; the cost is that we cannot certify semantic relevance of a crop, only its temporal provenance. We chose *per-helper declared span rules* over a single generic composition operator because each helper's temporal semantics differ (clip extraction moves in time, cropping does not), and a generic operator would either over-approximate spans (making closure vacuous) or under-approximate them (falsely rejecting valid chains); the cost is that adding a new helper requires a one-line rule. We chose *hard rejection with structured feedback* over soft penalties because the agent is a small 2B model trained via SFT+RL in VideoPkg, and a hard gate gives a crisp reward signal (closure violation = episode failure) that RL can optimize, whereas a soft penalty would be drowned out by answer-correctness reward; the cost is that the agent must learn to recover from rejection, which we mitigate by returning the offending and parent spans in the feedback. We chose to keep VideoPkg's helpers and CAVH loop unchanged and add provenance *outside* the helper implementations, because modifying helpers would break the teacher trajectories VideoPkg already collected; the cost is that we must maintain the `SPAN_RULES` table in sync with the helper set. A domain expert would not describe this as a variant of Toolformer/Gorilla-style tool retrieval or of process-reward-model step scoring, because PROVE-CAVH adds no selector and no learned value head—it adds a decidable closure invariant on a derived data structure (the ledger).

**Why it measures what we claim.** The computational quantity `closure_ok(aid)` measures *compositional attribution* (the motivation concept) because the named assumption is that each helper's declared span rule is a sound over-approximation of the temporal support its output actually depends on—i.e., a crop's pixels depend only on its parent frame's timestamp, and a perception label depends only on its input frame's timestamp; under this assumption, span containment is equivalent to attribution. This assumption fails when a helper's output depends on information outside its declared span—concretely, when `perceive` on a cropped frame uses global video context via the underlying VLM's temporal pooling beyond the crop's parent frame—in which case `closure_ok` reflects *declared* rather than *actual* provenance, and the ledger certifies a chain that is temporally closed but semantically leaky. The quantity `derivation_trace` measures *chained-operation identity* because the assumption is that CAVH's parent-ID tracking correctly records which artifacts the agent's code reads; this fails when the agent reads an artifact through an aliased Python variable that CAVH's tracer misses, in which case the trace reflects the agent's declared dataflow rather than its executed dataflow. The quantity `source_span` of the root measures *source-video grounding* because the assumption is that the input video timeline is the sole source of visual evidence; this fails when the agent calls an external perception service on a URL, in which case the root span no longer covers all evidence and closure is trivially satisfied off-source.

## Contribution

['PROVE-CAVH, a provenance-closed extension of the CAVH harness in which every VideoPkg helper call emits a span-and-trace provenance record and the harness enforces compositional closure by set-inclusion over the derivation trace, turning evidence attribution into a decidable per-step check.', 'A per-helper span-rule algebra (clip extraction, cropping, perception, concatenation) that makes composition of temporal spans well-defined across chained Code-as-Action calls, with a structured rejection feedback that a small agent can learn from under SFT+RL.', "A provenance ledger artifact that exposes, per episode, which chained operations were closure-violating, enabling diagnosis of where an agent's evidence chain drifts off the source video span."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Long-video QA with evidence windows (VITED-style) | Requires localizing spans, exposing provenance errors |
| Primary metric | Evidence-grounded answer accuracy | Rewards correct answers backed by admissible spans |
| Baseline | VideoPkg (CAVH, no closure gate) | Tests whether closure invariant adds anything |
| Baseline | VideoPkg + terminal evidence filter only | Isolates step-level vs. end-of-episode checking |
| Baseline | CAVH with generic hull-only span composition | Tests per-helper span rules vs. one operator |
| Ablation-of-ours | PROVE-CAVH with soft penalty instead of hard rejection | Tests hard-gate reward signal claim |
| Ablation-of-ours | PROVE-CAVH with declared spans only (no calibration) | Tests whether measured support calibration is necessary |
| Diagnostic metric | Soundness gap rate | Fraction of artifacts where declared span under-approximates measured support |
| Diagnostic metric | Off-source evidence chain rate | Fraction of agent trajectories containing at least one closure violation |
| Diagnostic metric | Episodes-to-threshold | Number of RL episodes to reach 80% of final grounded accuracy |

### Why this setup validates the claim

The central claim is that a decidable, per-helper span-containment invariant on a provenance ledger catches temporally leaky evidence chains that VideoPkg's terminal answer-correctness and evidence-grounding filter cannot, and that a hard gate gives the 2B agent a crisper reward signal than a soft penalty. The dataset must therefore contain questions whose answers require chaining multiple helpers (clip extraction, cropping, perception) across non-contiguous spans, so that leaky chains are possible and observable. The primary metric is evidence-grounded answer accuracy rather than raw accuracy, because raw accuracy can be gamed by elimination or by a lucky crop whose pixels happen to contain the answer while its declared provenance is wrong; grounding the metric to admissible spans makes the metric sensitive to exactly the failure mode the invariant targets. The unmodified VideoPkg baseline tests whether the invariant adds anything at all; the terminal-filter-only baseline tests whether checking at each step beats checking once at the end; the generic-hull baseline tests whether per-helper span rules are necessary or whether a single composition operator suffices. The soft-penalty ablation tests the reward-signal argument: if hard rejection is doing real work, the soft-penalty variant should show a smaller and noisier gain. The declared-spans-only ablation tests whether the calibration procedure (measuring actual support) is necessary or whether asserted span rules suffice. The diagnostic metrics quantify the soundness gap (declared vs. measured support) and the downstream impact on agent trajectories and RL sample efficiency, grounding the significance claim in measurable benefits beyond accuracy.

### Expected outcome and causal chain

**vs. VideoPkg (CAVH, no closure gate)** — On a case where the agent crops a frame from a clip whose parent window was extracted from a different part of the video than where the answer evidence lives, the baseline produces a plausible-looking observation whose provenance is silently off-source because CAVH tracks parent IDs but never checks span containment. Our method instead rejects the artifact at the offending step and returns the offending and parent spans, because `closure_ok` compares the crop's inherited span against its parent's span. We expect a noticeable accuracy gap concentrated on multi-hop questions requiring non-contiguous evidence, with near-parity on single-clip questions. Additionally, we expect the off-source evidence chain rate to be significantly lower for PROVE-CAVH, and the episodes-to-threshold to be shorter, because the hard gate provides a crisp reward signal.

**vs. VideoPkg + terminal evidence filter only** — On a case where the agent builds a chain of three helpers and the final observation is grounded but an intermediate crop was taken outside its parent's span, the baseline passes the terminal filter because the final evidence looks admissible, masking the intermediate leak. Our method instead flags the intermediate artifact at the step where it is created, because closure is checked per call rather than once at the end. We expect a gap concentrated on chains of length three or more, with parity on length-one chains.

**vs. CAVH with generic hull-only span composition** — On a case where the agent concatenates a clip and a crop from a distant region, the generic hull operator over-approximates the span to cover the whole video, making every subsequent containment check vacuous and admitting leaky chains. Our method instead applies per-helper rules so `crop_frame` and `perceive` inherit their parent span exactly, keeping the invariant non-vacuous. We expect the generic-hull baseline to show a closure-admission rate near one and an accuracy profile close to unmodified VideoPkg, while ours shows a lower admission rate and higher grounded accuracy on multi-hop subsets.

**vs. PROVE-CAVH with soft penalty** — On a case where the agent repeatedly violates closure but still receives partial reward, the soft-penalty variant may learn to trade off closure violations against answer correctness, leading to noisier training and lower final grounded accuracy. Our method instead treats closure violation as episode failure, giving a crisp reward signal. We expect the soft-penalty variant to show a smaller and noisier gain over VideoPkg, and a higher off-source evidence chain rate.

**vs. PROVE-CAVH with declared spans only (no calibration)** — On a case where `perceive` actually depends on frames outside its declared span (e.g., due to temporal pooling), the declared-spans-only variant will certify leaky chains as closed, inflating grounded accuracy on multi-hop subsets. Our method instead uses measured support from calibration, widening spans for unclosed helpers, which should reduce the soundness gap rate and improve grounded accuracy on multi-hop subsets. We expect the declared-spans-only variant to show a higher soundness gap rate and lower grounded accuracy on multi-hop questions.

### What would falsify this idea

If PROVE-CAVH's gain over unmodified VideoPkg is uniform across single-clip and multi-hop subsets rather than concentrated on multi-hop questions with non-contiguous evidence, the closure invariant is not catching the predicted failure mode and the central claim is wrong. Likewise, if the soft-penalty ablation matches the hard-gate variant, the reward-signal argument fails and the hard rejection is not doing the claimed work. If the declared-spans-only ablation matches the calibrated variant, the soundness assumption is not load-bearing and calibration is unnecessary.

## References

1. VideoPkg: Bringing Code-as-Action to Small Video Agents
