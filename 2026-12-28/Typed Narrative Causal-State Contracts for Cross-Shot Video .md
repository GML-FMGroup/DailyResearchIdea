# Typed Narrative Causal-State Contracts for Cross-Shot Video Generation

## Motivation

Existing video-generation pipelines verify fidelity shot by shot: UniVA-Skill's Skill-to-Workflow Planning freezes per-shot prompts and Approval-Bound Execution gates each media call on plan-version match, yet neither contract contains a cross-shot state variable, so a chase can silently break at a cut (the reported 12.75 s failure) while every individual call remains approved. The same structural gap recurs across branches: LongDiff and the persistent/world-model lines condition coherence on within-generation positional or spatial-temporal scene state, and video-understanding agents such as Deep Video Discovery operate over already-rendered long video rather than enforcing narrative state between separately generated shots. Because no ancestor carries an explicit, typed narrative causal state across shot boundaries, prompt-level approval cannot distinguish a continuity-preserving transition from a continuity-breaking one.

## Key Insight

A cross-shot narrative invariant is checkable only if the state it constrains is declared before generation and the observed state after each call is written back into the same versioned contract, so that approval certifies a state transition rather than a prompt string.

## Method

## Typed Narrative Causal-State Contracts (NCSC)

**(A) What it is.** NCSC augments UniVA-Skill's execution contract with a typed causal-state ledger: a storyboard plan declares a finite set of typed state variables, each shot carries a precondition and postcondition over those variables, and every media call must return an observed state update that a deterministic verifier checks against the next shot's precondition before the next call is approved. Inputs are the brief, the storyboard, and the frozen prompts; outputs are a versioned state-transition contract and an approve/block/escalate decision per media call. The load-bearing assumption is stated explicitly: a vision-LLM tagger can recover the declared discrete state variables from a generated shot's pixels accurately enough that a deterministic comparison on those labels is a valid proxy for true cross-shot causal continuity. NCSC therefore treats tagger reliability as part of the contract rather than as an implementation detail: the schema is restricted to variables with demonstrated tagger agreement, the tagger emits per-variable confidence and k-sample agreement, and the verifier is three-valued so that only high-confidence violations block the next call.

**(B) How it works.**

```pseudocode
# Phase 1: Plan-time declaration (Skill-to-Workflow Planning)
state_schema = {
  # core tier: observable variables, must pass calibration gate (see Phase 0)
  prop_state:      Map[PropId -> Enum{held, dropped, on_screen, absent}],
  shot_boundary:   Enum{cut, match_on_action, continuous},
  # advisory tier: latent relational variables, never block on their own
  pursuit_active:  Bool,
  pursuer_pos:     Enum{frame_left, frame_center, frame_right, offscreen},
  camera_relation: Enum{behind, side, front, inside}
}
for shot s in storyboard:
    contract[s].pre  = predicate over state_schema   # e.g. pursuit_active == True
    contract[s].post = predicate over state_schema   # e.g. pursuer_pos in {center,right}
    contract[s].prompt_frozen = prompt(s)
contract.version = hash(storyboard, state_schema, pre/post, prompts)

# Phase 0: Tagger calibration gate (run once before any precondition-satisfaction claim)
# Human-label a held-out subset of 60 generated shots (15 per genre x 4 shots) for every
# schema variable; compute per-variable accuracy and confusion matrix.
# A variable enters the core tier only if accuracy >= 0.90 and Cohen's kappa >= 0.80
# against the human labels; otherwise it is demoted to the advisory tier.
# Tagger prompt and schema are pre-registered verbatim before calibration.

# Phase 2: Approval gate (Approval-Bound Execution)
approve(contract.version)  # human reviews storyboard + typed pre/post, not just prompts

# Phase 3: Per-call execution and state write-back
ledger = init(state_schema)          # initial state from brief
for shot s in storyboard:
    assert verify(ledger.state, contract[s].pre) != FAIL   # precondition check
    media_call(s.prompt_frozen, contract.version)
    # vision-LLM tagger: k=3 independent samples at temperature 0.2, majority vote,
    # emits per-variable label + confidence + agreement fraction
    observed, conf, agree = extract_state(s.output_video, state_schema, k=3)
    ledger.append(shot=s, observed=observed, conf=conf, agree=agree,
                  contract_version=contract.version)
    decision = verify(observed, contract[s].post, conf, agree)
    if decision == FAIL:
        block_next_shot(); emit(counterexample=ledger.last_transition)
    elif decision == ABSTAIN:
        escalate_to_human(ledger.last_transition)   # no automatic block

# Phase 4: Transition verifier (deterministic, three-valued)
def verify(state, predicate, conf, agree):
    # exact typed comparison, no learned score
    if not predicate(state):
        # only a high-confidence violation blocks; low confidence abstains
        if all(conf[v] >= 0.80 and agree[v] >= 2/3 for v in predicate.vars):
            return FAIL
        return ABSTAIN
    return PASS
```

**(C) Why this design.** We chose a deterministic typed predicate verifier over a learned continuity classifier because the failure we target is a declared invariant violation, not a perceptual quality judgment, accepting the cost that only state variables the planner can type and a vision tagger can extract are checkable. We chose to write observed state back into the same versioned contract rather than keep a separate audit log because approval must bind to the state transition, not merely the prompt, accepting the cost that any state-schema edit forces re-approval and re-hashing. We chose per-shot pre/postconditions over a single end-of-film check because a cross-shot break like the 12.75 s cut must be localized to the transition that caused it, accepting the cost of more verifier calls and a stricter tagger requirement at every boundary. We chose a three-valued verifier with a calibration gate over exact-match blocking because a tagger error on a latent variable would otherwise become a false block, accepting the cost that some genuine violations are escalated to a human rather than blocked automatically. This is not a variant of retrieval-augmented generation or of LongDiff-style within-generation positional correction: those methods operate inside one generation or retrieve context, whereas NCSC enforces a typed invariant across separately approved calls, and a domain expert would not describe it as RAG because no retrieval step exists — the ledger is a write-back state machine.

**(D) Why it measures what we claim.** The precondition-satisfaction rate measures cross-shot narrative causal continuity because the assumption is that the planner's typed pre/post predicates faithfully encode the brief's causal dependencies (e.g. pursuit_active must persist across a cut) and that the vision-LLM tagger's labels are faithful to the rendered state; this assumption fails when the planner omits a dependency or the tagger mislabels pursuer_pos, in which case the metric reflects schema coverage and tagger accuracy rather than true continuity. The transition-violation count measures localization of continuity breaks because the assumption is that the first failed postcondition identifies the causal shot boundary; this assumption fails when a break originates two shots earlier and only surfaces later, in which case the count reflects detection latency rather than the true break point. The approval-to-execution version match measures contract integrity because the assumption is that hashing the storyboard, schema, predicates, and frozen prompts captures all creator decisions; this assumption fails when a decision lives outside the contract (e.g. an unrecorded edit), in which case the match reflects hash coverage rather than decision fidelity. The tagger calibration accuracy measures the validity of the proxy because the assumption is that per-variable accuracy >= 0.90 and kappa >= 0.80 on the 60-shot human-labeled subset bounds extraction error; this assumption fails when the calibration subset is unrepresentative of the evaluation films, in which case reported precondition satisfaction reflects calibration-set fit rather than tagger reliability on the test set.

## Contribution

(1) A typed cross-shot narrative causal-state contract that extends UniVA-Skill's frozen-prompt execution contract with declared state variables and per-shot pre/postconditions, turning approval-bound provenance into a checkable state-transition invariant. (2) A deterministic transition verifier with observed-state write-back that localizes continuity breaks to the shot boundary where a postcondition fails, blocking the next media call before approval. (3) A versioned state-transition contract schema and ledger format that is portable across separately generated shots and compatible with the existing Plan-Act harness protocol.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|------|--------|------------------------|
| Dataset | Paired Seedance 2.5 briefs, 16 criteria, 3 genres (chase, dialogue, object handoff), 4 shots each | Matches harness evaluation; spans three narrative genres |
| Primary metric | Precondition-satisfaction rate at shot boundaries (core-tier variables only) | Directly measures declared cross-shot causal continuity |
| Secondary metrics | Tagger per-variable accuracy and confusion matrix on 60-shot human-labeled subset; false-block rate; missed-violation rate; caught-before-next-shot vs caught-after-full-review counts | Bounds the load-bearing tagger assumption and localizes gains |
| Baseline 1 | Direct generation | Tests whether planning plus contracts is needed |
| Baseline 2 | UniVA-Skill planned films | Tests whether typed state contracts add value |
| Baseline 3 | Prompt-only approval boundary | Isolates state-ledger contribution from approval gating |
| Ablation-of-ours | NCSC without postcondition write-back | Tests whether observed-state write-back is load-bearing |
| Ablation-of-ours 2 | NCSC with exact-match verifier (no confidence/abstain) | Tests whether the three-valued verifier reduces false blocks |
| Backend | Primary: Seedance 2.5; fallback: open-source image-to-video model + locally hosted vision-language model | Reproducible without proprietary API access |

### Why this setup validates the claim

The design forms a falsifiable ladder. Direct generation tests the sub-claim that a storyboard-plus-contract pipeline is necessary at all: if it matches NCSC on cross-shot invariants, planning is doing nothing. UniVA-Skill planned films test the sharper sub-claim that frozen prompts and approval alone are insufficient, because that baseline already has the harness, the skills, and the approval gate but no typed state ledger; any gap between it and NCSC isolates the contribution of typed pre/postconditions. The prompt-only approval baseline separates the approval mechanism from the state machine, so a gain cannot be credited to gating. The ablation removes postcondition write-back, testing whether the ledger actually constrains the next call rather than merely documenting it. The exact-match ablation tests whether the confidence-gated three-valued verifier is what keeps tagger error from becoming false blocks. Precondition-satisfaction rate is the right primary metric because the central claim is about declared cross-shot causal invariants, and it is measured at the exact boundary where the mechanism acts; perceptual quality metrics would not distinguish a causally continuous film from a visually smooth one that breaks the pursuit. Because the metric depends on the tagger, the 60-shot human-labeled calibration subset is reported first as a gate: per-variable accuracy and confusion matrix must clear 0.90 accuracy and 0.80 kappa for a variable to enter the core tier, and the false-block and missed-violation rates are reported alongside the primary metric so that a gain cannot be attributed to tagger error. Running the same protocol on a second backend and three genres tests whether the effect is a property of the contract rather than of one generator.

### Expected outcome and causal chain

**vs. Direct generation** — On a brief where a pursuit must persist across a cut, direct generation produces a film that meets most local criteria but drops the pursuer or reverses the camera relation after the cut, because a single prompt has no representation of cross-shot state and no gate between calls. Our method instead declares `pursuit_active` and `camera_relation` as typed variables, checks the postcondition after each shot, and blocks the next call when the tagger reports a high-confidence violation. We expect a noticeable gap on the cross-shot invariant subset of criteria and rough parity on single-shot criteria, mirroring the planned-versus-direct split reported for the harness.

**vs. UniVA-Skill planned films** — On a case where the storyboard is approved and prompts are frozen but shot three silently changes the pursuer's screen position, the planned-film baseline accepts the output because its contract binds prompts and plan versions, not observed state. Our method writes the tagger's observed state into the ledger and fails the postcondition before shot four is approved, producing a localized counterexample at the offending transition. We expect NCSC to show a modest but consistent edge concentrated on multi-shot causal criteria, with parity on criteria that do not depend on declared state variables, and we report how many violations are caught before rendering the next shot versus only after full-film review.

**vs. Prompt-only approval boundary** — On a case where approval is bound to prompts but no state schema exists, the baseline cannot detect a break that is visible only as a violated invariant, because there is nothing typed to compare against. Our method's deterministic verifier compares exact typed values, so the same break surfaces as a failed postcondition rather than an unremarked visual drift. We expect the gap to appear specifically on invariant-violating cases and to vanish on cases where the break is a perceptual quality issue outside the schema, confirming the mechanism targets declared causality rather than general quality.

**Tagger calibration and error propagation** — Before any precondition-satisfaction claim, we report per-variable accuracy and confusion matrix on the 60-shot human-labeled subset. We expect core-tier variables (`prop_state`, `shot_boundary`) to clear 0.90 accuracy and 0.80 kappa, while latent relational variables (`camera_relation`, `pursuer_pos` under occlusion) fall below the gate and are demoted to the advisory tier. We expect the exact-match ablation to show a higher false-block rate than the three-valued verifier at the same tagger error rate, and we report the false-block and missed-violation rates as a function of tagger error so the primary metric is bounded by extraction error rather than reported in isolation.

### What would falsify this idea

If the precondition-satisfaction gain over UniVA-Skill planned films is uniform across single-shot and cross-shot criteria rather than concentrated on transitions with declared state variables, the ledger is not doing causal work. If the no-write-back ablation matches full NCSC, the observed-state write-back is not load-bearing and the central claim fails. If core-tier tagger accuracy on the human-labeled subset falls below 0.90, the primary metric cannot be interpreted as cross-shot continuity and the claim is unsupported.

## References

1. UniVA-Skill: A Full-Stack Agent Harness for Video Production Automation
