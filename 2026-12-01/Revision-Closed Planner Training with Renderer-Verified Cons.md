# Revision-Closed Planner Training with Renderer-Verified Consistency for Streaming Interactive Video

## Motivation

Streaming interactive video generators must keep a semantic plan coherent when a user revises instructions mid-stream, yet current planners are trained only on a static annotation distribution and never experience revision. Semantic Forcing (arxiv:2611.41909) trains its autoregressive LM planner on the fixed EventVid corpus, so the planner's prediction space is closed only under the event transitions present in that corpus; GameGen-X (venue:iclr:2025:5fbc431bbe5a) sidesteps the problem by decoupling control into a separately-trained InstructNet, which structurally cannot make the semantic plan itself revision-aware. The recurring failure across this paper-tree is that control is either bolted on after planning (GameGen-X) or never exercised during planning (Semantic Forcing), leaving the plan unclosed under instruction revision.

## Key Insight

A semantic plan is revision-closed exactly when its predicted tokens remain the sufficient statistic for renderer output under an intervention on the instruction, so training the planner on simulated instruction revisions and scoring plans by the renderer's event-consistency after the revision makes the plan's causal sufficiency an explicit, optimizable property rather than an untested assumption.

## Method

**What it is.** We introduce RECAP (Revision-Event Closed-planner Adaptation Procedure), a training regime for the Semantic Forcing planner that (i) generates interactive control-conditioned rollouts by simulating mid-stream instruction revisions and (ii) adds a renderer-verified causal-consistency objective. Inputs: the EventVid corpus, the frozen causal diffusion renderer, and a revision simulator. Outputs: a revision-closed planner checkpoint plus a per-chunk consistency score used as the training signal.

**Load-bearing assumption (stated explicitly).** RECAP's hinge gap and reconstruction term assume the frozen causal diffusion renderer's output is a deterministic, plan-dominated function of the semantic plan plus memory, so that the counterfactual gap `cons_base - cons_rev` (and `L_render`) attributes renderer output differences to the planner's instruction-conditioned plan rather than to memory retrieval, stochastic sampling, or renderer priors. We make this assumption testable with a plan-perturbation control (Phase 0 below): for each counterfactual pair we additionally render a plan-swapped chunk `chunk_swap = RENDERER(plan_base, memory=rollout.semantic_memory)` with the *same* memory and instruction as `chunk_rev` but the plan tokens of the no-revision branch, and we measure the plan-to-render sensitivity `S = ||chunk_rev - chunk_swap||_1`. If `S` is below a fixed threshold `tau_S = 0.05` (in normalized pixel units) on more than 20% of calibration clips, the renderer is memory-dominated on those clips and we exclude them from the hinge term (they still contribute to `L_plan`), so the training signal is not silently reading memory quality. This calibration is run once on a 512-clip held-out calibration split before training and the per-clip mask is frozen.

**How it works.**

```pseudocode
# Phase 0: renderer plan-sensitivity calibration (run once, frozen mask)
for each clip in CALIB_SPLIT (512 clips from EventVid multi-event):
    plan_a, plan_b = PLANNER.rollout(clip.instr), PLANNER.rollout(clip.instr)  # same instr, two plans
    chunk_a = RENDERER(plan_a, memory=clip.memory)
    chunk_b = RENDERER(plan_b, memory=clip.memory)
    S_clip  = ||chunk_a - chunk_b||_1 / num_pixels          # plan-to-render sensitivity
    mask[clip] = (S_clip >= tau_S)                          # tau_S = 0.05, normalized pixel units
# clips with mask=False are excluded from L_cons only; L_plan and L_render still apply

# Phase 1: revision-conditioned rollout construction
for each multi-event clip (v, annotations, instruction_seq) in EventVid:
    t_rev ~ Uniform(0.3*T, 0.8*T)          # revision time, avoid clip edges
    instr_pre  = instruction_seq[:t_rev]
    instr_post = SAMPLE_REVISION(instruction_seq, t_rev, mode)  # mode in {topic_shift, entity_swap, style_change}
    rollout = PLANNER.rollout(instr_pre, context=None)
    # Phase 2: counterfactual plan pairs at the revision boundary
    plan_base = PLANNER.continue(rollout.semantic_tokens, instr_pre)   # no-revision branch
    plan_rev  = PLANNER.continue(rollout.semantic_tokens, instr_post)  # revision branch
    # Phase 3: renderer-verified causal consistency
    chunk_base = RENDERER(plan_base, memory=rollout.semantic_memory)
    chunk_rev  = RENDERER(plan_rev,  memory=rollout.semantic_memory)
    cons_base  = EVENT_CONSISTENCY(chunk_base, annotations_after(t_rev))
    cons_rev   = EVENT_CONSISTENCY(chunk_rev,  annotations_after(t_rev))
    # Phase 4: closed-loop loss
    L_plan   = -log p(plan_rev | instr_post, rollout.semantic_tokens)   # imitation on revised branch
    L_cons   = mask[clip] * max(0, cons_base - cons_rev + margin)        # hinge, margin=0.1
    L_render = ||chunk_rev - v_after(t_rev)||_1                         # reconstruction
    loss     = L_plan + lambda_cons * L_cons + lambda_render * L_render  # lambda_cons=0.5, lambda_render=1.0
    UPDATE(PLANNER, loss); FREEZE(RENDERER)
```

`EVENT_CONSISTENCY` is a fixed, non-learned score: the fraction of annotated post-revision events whose visual semantic tokens match the rendered chunk's predicted tokens under the planner's own token vocabulary (a token-overlap F1 against ground-truth event annotations), so it is a direct readout of whether the plan still predicts the annotated event sequence after the revision. We calibrate this proxy on a 512-clip held-out set of revision rollouts by reporting Spearman correlation between `EVENT_CONSISTENCY` and human event-preservation judgments (3 annotators, majority vote, 5-point Likert), and we stress-test the vocabulary-disjoint failure mode by constructing a vocabulary-disjoint event split (events whose token sets are disjoint from the training event vocabulary) and reporting `EVENT_CONSISTENCY` separately on that split.

**Why this design.** We chose simulated instruction revisions over the fixed EventVid annotation order because the planner must be trained on the distribution it is deployed under, accepting that simulated revisions are a proxy for real user edits and may under-cover adversarial revisions. We chose a hinge on the counterfactual consistency gap (`cons_base - cons_rev`) over a direct consistency reward because the gap isolates the effect of the instruction intervention from baseline renderer quality, accepting that the margin becomes a sensitive hyperparameter. We chose to freeze the renderer and update only the planner because the renderer is the ground-truth judge of whether a plan is sufficient, accepting that planner updates cannot correct renderer errors. We chose token-overlap event consistency over a learned judge because a learned judge would reintroduce the coupling between planner and judge that prior work (e.g., a learned reward model) already suffers from, accepting coarser granularity. A domain expert would not describe RECAP as a variant of GameGen-X's InstructNet fine-tuning: InstructNet adapts a separate control module on a frozen generator, whereas RECAP intervenes on the instruction inside the planner's own autoregressive context and scores the resulting plan through the renderer, so the trained quantity is the plan's revision-conditioned sufficiency rather than a control embedding.

**Why this measures what we claim.** The hinge gap `cons_base - cons_rev` measures revision-closure of the semantic plan because it assumes the counterfactual renderer output difference is attributable to the instruction intervention alone (all other context, memory, and renderer weights held fixed); this assumption fails when the revision simulator produces an instruction that is out-of-distribution relative to EventVid annotations, in which case the gap reflects simulator artifact rather than planner closure. The imitation term `L_plan` measures instruction-conditioned plan fidelity because it assumes the revised instruction is a sufficient statistic for the annotated post-revision event sequence; this fails when a revision is under-specified (e.g., a style change with no event implication), in which case `L_plan` measures annotation noise. The reconstruction term `L_render` measures plan sufficiency for rendering because it assumes the renderer's output is a deterministic function of the plan plus memory; this fails when memory retrieval dominates the renderer, in which case `L_render` measures memory quality rather than plan quality. `EVENT_CONSISTENCY` measures event preservation because it assumes token overlap with ground-truth annotations is a valid proxy for event identity; this fails when distinct events share vocabulary, in which case it measures lexical overlap.

## Contribution

(1) RECAP, a closed-loop training regime for an autoregressive semantic planner that constructs revision-conditioned rollouts and optimizes a renderer-verified counterfactual consistency hinge, making revision-closure an explicit training target rather than an untested assumption. (2) A design principle: the counterfactual gap between the no-revision and revision renderer branches is a usable training signal for planner closure, isolating the instruction intervention from baseline renderer quality. (3) A revision simulator and consistency-scoring procedure over EventVid that yields revision-conditioned planner checkpoints and per-chunk consistency scores for downstream evaluation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EventVid multi-event split | Event-centric annotations enable revision-boundary counterfactuals |
| Dataset (stress) | Vocabulary-disjoint event split (events whose token sets are disjoint from training event vocabulary) | Tests EVENT_CONSISTENCY failure mode F |
| Primary metric | Post-revision event-consistency F1 | Directly reads plan sufficiency after instruction revision |
| Secondary metric | Spearman correlation between EVENT_CONSISTENCY and human event-preservation judgments (3 annotators, majority vote, 5-point Likert) on 512 held-out revision rollouts | Calibrates the proxy as a sufficiency readout |
| Baseline | Semantic Forcing planner (no RECAP) | Tests whether revision training closes the gap |
| Baseline | GameGen-X InstructNet fine-tuning | Tests planner-internal intervention vs control-module adaptation |
| Baseline | Naive autoregressive + extended context | Tests whether memory alone explains gains |
| Ablation-of-ours | RECAP without hinge gap (direct consistency reward) | Isolates counterfactual gap as the causal ingredient |
| Ablation-of-ours | RECAP without plan-sensitivity mask (all clips in L_cons) | Tests whether memory-dominated clips corrupt the signal |

### Why this setup validates the claim

The central claim is that revision-conditioned training with a counterfactual consistency gap makes the Semantic Forcing planner closed under mid-stream instruction revisions. EventVid is the right substrate because its multi-event annotations supply ground-truth post-revision event sequences, so the consistency score has a non-circular referent. The un-adapted Semantic Forcing planner tests the base sub-claim that the original planner is revision-blind; GameGen-X's InstructNet tests whether adapting an external control module suffices versus intervening inside the planner's own context; the naive autoregressive baseline tests whether simply extending memory closes the gap. The ablation — replacing the hinge gap with a direct consistency reward — is the decisive one: if RECAP's gain comes from the counterfactual isolation, removing the gap should collapse the advantage even though the direct reward is otherwise similar. The plan-sensitivity mask ablation tests the load-bearing assumption directly: if excluding memory-dominated clips does not change the result, the hinge gap is not reading memory quality. The vocabulary-disjoint split and the human-correlation calibration test the EVENT_CONSISTENCY proxy's validity as a sufficiency readout, so improvements cannot be attributed to planner-judge coupling or lexical overlap. Post-revision event-consistency F1 is the right metric because it reads the plan through the frozen renderer.

### Expected outcome and causal chain

**vs. Semantic Forcing planner (no RECAP)** — On a case where a topic shift arrives mid-clip (e.g., an event sequence pivoting from a chase to a conversation), the baseline continues the pre-revision event trajectory because its planner was trained only on fixed annotation order and has no signal that instructions can be revised. Our method instead trains the planner on revision-conditioned rollouts with the hinge gap, so it learns to re-plan at the boundary, yielding visibly higher post-revision consistency F1 concentrated on multi-event clips with sharp topic shifts, with near-parity on single-event clips.

**vs. GameGen-X InstructNet fine-tuning** — On a case where an entity swap changes which character acts (e.g., a style change with no event implication), the baseline's control module adjusts latent control signals but leaves the planner's semantic token predictions anchored to the original entity, because InstructNet adapts an external module on a frozen generator rather than the plan itself. Our method instead updates the planner's autoregressive context so the revised instruction propagates into the semantic tokens, producing a larger consistency gain specifically on entity-swap and topic-shift subsets and a smaller gain on pure style changes where the plan is unchanged.

**vs. Naive autoregressive + extended context** — On a long multi-event clip where a revision arrives after many chunks, the baseline's extended context accumulates compounding error and dilutes the revision signal, because longer context does not by itself teach the planner to treat the instruction as authoritative. Our method instead scores the counterfactual gap through the renderer, so the revision signal is sharpened rather than diluted, and we expect the gap between RECAP and this baseline to widen with clip length while staying modest on short clips.

### What would falsify this idea

If RECAP's consistency gain were uniform across topic-shift, entity-swap, and style-change subsets — rather than concentrated where the predicted revision-blindness failure occurs — the claim that revision-conditioned training closes a specific planner gap would be wrong. Equally, if the hinge-gap ablation matched full RECAP, the counterfactual isolation would not be the causal ingredient; and if the plan-sensitivity mask ablation matched full RECAP, the hinge gap would not be reading plan sufficiency.

## References

1. Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation
