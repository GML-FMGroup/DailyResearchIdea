# Counterfactual Attribution of Acoustic Intent and Delegated-Agent State in Full-Duplex Speech Dialogue

## Motivation

Full-duplex systems such as LLaDA3.0-Live decouple dialogue from background agent execution, and benchmarks such as VoxDialogue show that paralinguistic acoustic cues carry intent that text cannot recover, yet both lines of work supervise a single dialogue stream in which user acoustic intent and concurrent delegated-agent state are additive covariates. Preference-alignment methods such as Aligning Spoken Dialogue Models from User Interactions likewise score whole responses without separating which latent source caused a turn's dynamics, so a response that is fluent and preferred can still be driven by a stale agent state rather than by the user's prosody or backchannel timing. The root cause is structural: without an intervention that holds one channel fixed while perturbing the other, the two sources are not identifiable from observational logs, and no amount of added acoustic or temporal supervision on one stream removes that non-identifiability.

## Key Insight

Because delegated-agent state enters the dialogue model only through an explicit, externally writable execution channel while user acoustic intent enters only through the audio encoder, a paired counterfactual replay that swaps one channel while holding the other fixed makes source attribution identifiable as a difference in response likelihood, a quantity that observational preference supervision cannot compute.

## Method

## A. What it is
**CADA (Counterfactual Acoustic–Delegation Attribution)** is a training and evaluation mechanism for full-duplex speech dialogue models that decouples user acoustic intent from concurrent delegated-agent state on two causally linked channels and supervises an explicit attribution label `a ∈ {user_acoustic, agent_state, both, neither}` for each generated turn. Inputs: a streaming audio segment `x_audio`, a delegated-agent state snapshot `s_agent` (structured execution trace plus status token), and a candidate response `y`. Outputs: a per-turn attribution distribution `p(a | x_audio, s_agent, y)`, a counterfactual attribution margin `Δ`, and an attribution-augmented preference label used for alignment.

**Load-bearing assumption (stated explicitly).** CADA's contrasts are only interpretable if each swap is a *surgical, single-channel intervention*: the acoustic swap must hold lexical content, speaker identity, and agent state fixed while changing only the paralinguistic attribute, and the agent swap must change only the execution-status token while audio is byte-identical and the swapped state is not recoverable from dialogue history. If either swap leaks into the other channel, `delta_ac` and `delta_ag` reflect lexical drift, TTS domain shift, or context-recoverable redundancy rather than causal necessity. CADA therefore gates every swap through the verification checks in Phase 2 and reports contrasts only on swaps that pass.

## B. How it works

```pseudocode
# Phase 1 — Channel-separated forward pass (one shared backbone, two entry points)
# Audio enters ONLY through the streaming encoder E_a; agent state enters ONLY
# through a typed state tokenizer E_s appended after a channel delimiter <AGENT>.
h_a = E_a(x_audio)                      # user acoustic channel
h_s = E_s(s_agent)                      # delegated-agent channel (writable, replayable)
h_d = DialogueBackbone(h_a, h_s)        # Thinker-style backbone, causal timeline
logits = Talker(h_d)                    # streaming speech decoder

# Phase 2 — Counterfactual replay (the identifiability step)
# Two interventions are always constructed from the same logged episode:
#   (i)  acoustic swap: x_audio -> x_audio' (same lexical content, perturbed
#        prosody/rate/emphasis/backchannel timing, produced by a prosody-transfer
#        TTS conditioned on a VoxDialogue attribute label)
#   (ii) agent swap: s_agent -> s_agent' (same schema, different execution status,
#        e.g. task-complete vs task-pending, drawn from a replay buffer)
#
# Verification gates (applied before any contrast is computed):
#   G1 lexical invariance: ASR(x_audio') == ASR(x_audio) on the frozen ASR model;
#      reject the swap if WER > 0.0 (exact transcript match required).
#   G2 TTS-vs-human support: cosine distance between the mean-pooled acoustic
#      embedding of x_audio' and the spontaneous-speech centroid of the same
#      VoxDialogue attribute subset must be <= the 95th percentile of that
#      subset's own human-human distances; reject otherwise.
#   G3 attribute fidelity: a frozen attribute classifier (trained on the 12
#      VoxDialogue attribute labels) must assign x_audio' to the intended
#      attribute with confidence >= 0.8; reject otherwise.
#   G4 speaker-identity control: speaker-embedding cosine(x_audio, x_audio') >= 0.9;
#      reject otherwise.
#   G5 context-recoverability probe: a probe classifier trained to predict
#      s_agent from dialogue history alone must have accuracy <= 0.6 on the
#      swapped state; reject the agent swap otherwise.
# Only swaps passing G1-G4 (acoustic) and G5 (agent) enter the contrast set.
L_obs   = log p(y | x_audio,  s_agent )
L_ac    = log p(y | x_audio', s_agent )      # acoustic intervened, agent fixed
L_ag    = log p(y | x_audio,  s_agent')      # agent intervened, acoustic fixed
L_both  = log p(y | x_audio', s_agent')

# Phase 3 — Attribution scores as second-order likelihood contrasts
delta_ac = L_obs - L_ac        # sensitivity of y to user acoustic intent
delta_ag = L_obs - L_ag        # sensitivity of y to delegated-agent state
Delta    = delta_ac - delta_ag # signed attribution margin
interaction = L_obs - L_ac - L_ag + L_both   # non-additivity term
# Architectural non-additivity control: the same interaction is computed on a
# matched additive-control backbone (identical architecture, h_a and h_s
# concatenated with cross-attention disabled); the reported interaction is
# interaction - interaction_control.

# Phase 4 — Attribution supervision (labels from paired human/AI annotation
# of which source the turn's dynamics were actually driven by)
# Label protocol: annotators are shown the audio, the transcript, AND the
# agent execution trace; where the trace is not shown, the label set is
# restricted to {user_acoustic, neither}.
L_attr = CE( softmax([delta_ac, delta_ag, interaction]) , a_label )
L_pref = -log sigmoid( beta * (Delta_y+ - Delta_y-) )   # preference pair, attribution-aware
L_total = L_ce + lambda_attr * L_attr + lambda_pref * L_pref
#   lambda_attr = 0.5, lambda_pref = 0.3, beta = 2.0 (fixed, not tuned per dataset)

# Phase 5 — Evaluation under concurrent delegation
for each VoxDialogue attribute subset A_k (12 attributes):
    run episodes with a live background agent emitting s_agent
    report attribution accuracy, Δ calibration, and attribute-conditioned
    response appropriateness with agent state held fixed vs varied
```

**Why this design.** We chose an explicit, externally writable `<AGENT>` channel over a learned disentanglement head because the anti-pattern here is real: user prosody and agent status are coupled in observational logs, and no independence regularizer can manufacture separation the data lacks. Making agent state a *typed, replayable token sequence* turns separation into an interface property rather than a statistical hope, accepting the cost that the model must be retrained with the delimiter and that any agent state not expressible in the schema is invisible to attribution. We chose prosody-transfer TTS conditioned on VoxDialogue attribute labels over human re-recording for the acoustic intervention because it gives exact attribute-level control and scales to 4.5K-style multi-turn sets, accepting the cost that TTS-induced prosody may be out of distribution relative to spontaneous speech. We chose a signed margin `Δ = delta_ac − delta_ag` over separate per-source classifiers because a single scalar makes the preference signal directly comparable across pairs and forces the two channels to compete, accepting the cost that a turn genuinely driven by both sources is compressed into an intermediate value that only the interaction term recovers. We chose offline preference optimization on the attribution-augmented pairs over online RL because the counterfactual pairs are precomputed and fixed, accepting the cost that the policy cannot explore attributions absent from the replay buffer. This is not a variant of LLaDA3.0-Live's delegation decoupling: that system separates dialogue from background execution for latency and information integration, whereas CADA uses the separation as an *experimental handle* to compute likelihood contrasts that LLaDA3.0-Live never forms, and it is not a variant of VoxDialogue's acoustic-attribute benchmarking, which measures whether cues are understood but never intervenes on a second concurrent channel to ask which channel caused the response.

**Why it measures what we claim.** The quantity `delta_ac = L_obs − L_ac` measures causal necessity of user acoustic intent for the response because the acoustic swap holds lexical content and agent state fixed and perturbs only paralinguistic attributes; this assumption fails when the prosody transfer also alters ASR-transcribed lexical content or when the model ignores audio entirely, in which case `delta_ac` reflects lexical drift or zero sensitivity rather than acoustic attribution. The quantity `delta_ag = L_obs − L_ag` measures causal necessity of delegated-agent state because the agent swap changes only the execution-status token while audio is byte-identical; this assumption fails when the agent state is redundant with conversational history already in the dialogue context, in which case `delta_ag` understates true influence because the backbone can recover the state from context. The interaction term `L_obs − L_ac − L_ag + L_both` measures non-additive coupling between the two channels because a purely additive model yields exactly zero; this assumption fails when the backbone's attention mixes the two channels nonlinearly even without genuine semantic coupling, in which case the term reflects architectural cross-attention rather than source interaction. The signed margin `Δ` measures which source dominated the turn because a larger likelihood drop under one intervention identifies that source as load-bearing; this assumption fails when both interventions produce large drops, in which case `Δ` cancels to near zero and the turn is misread as unattributed rather than jointly attributed. The attribution label `a` measures the ground-truth source of conversational dynamics because annotators observe both the acoustic attribute and the agent status; this assumption fails when annotators cannot see the background agent state, in which case the label reflects only the audible channel and the agent-state class is systematically under-labeled.

## C. (covered above in Why this design)
## D. (covered above in Why it measures what we claim)

## Contribution

(1) CADA, a counterfactual attribution mechanism that makes user-acoustic versus delegated-agent causation identifiable in full-duplex dialogue by exploiting the writable agent-state channel as an intervention handle and computing second-order likelihood contrasts, rather than adding a disentanglement head to an observationally coupled stream. (2) An attribution-augmented preference-alignment objective in which preference pairs are scored by a signed counterfactual attribution margin, extending spoken-dialogue preference learning from whole-response preference to source-attributed preference. (3) An evaluation protocol that instantiates VoxDialogue-style acoustic attribute subsets under concurrent background-agent delegation, with paired agent-state interventions, to test whether acoustic-attribute understanding survives when a second causal channel is active.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VoxDialogue 12-attribute multi-turn spoken dialogue | Attribute-labeled acoustic cues enable controlled interventions |
| Primary metric | Attribution-conditioned response appropriateness under agent swap | Detects whether response tracks the correct causal channel |
| Baseline | LLaDA3.0-Live | Strong open full-duplex model with delegation decoupling |
| Baseline | SALMONN-omni | Standalone full-duplex LLM without codec injection |
| Baseline | Freeze-Omni | Low-latency duplex model with frozen textual backbone |
| Ablation-of-ours | CADA without counterfactual replay | Isolates the contribution of the intervention step |
| Ablation-of-ours | CADA with unverified swaps (G1-G5 gates disabled) | Isolates the contribution of the intervention verification |
| Ablation-of-ours | CADA with additive-control backbone (cross-attention disabled) | Isolates architectural non-additivity from semantic coupling |
| Validation | ASR lexical drift, TTS-vs-human support, attribute fidelity, speaker-identity, context-recoverability probes | Directly tests the load-bearing surgical-intervention assumption |

### Why this setup validates the claim
VoxDialogue is the right substrate because its 12 acoustic attribute subsets give us the controlled prosody perturbations CADA's acoustic swap requires, while the concurrent delegated-agent state supplies the second causally linked channel that the benchmark itself never intervenes on. The primary metric—attribute-conditioned response appropriateness when agent state is held fixed versus varied—directly tests the central claim that CADA's attribution signal reflects the load-bearing channel rather than observational correlation: a model that merely reads audio cues or merely reads agent status will look fine when the two agree but will degrade when they are decoupled. LLaDA3.0-Live tests whether explicit delegation decoupling alone suffices; SALMONN-omni tests whether a standalone speech LLM with dynamic thinking already attributes correctly; Freeze-Omni tests a frozen-backbone duplex baseline. The no-replay ablation isolates whether the gain comes from the counterfactual identifiability step rather than from the extra attribution head or delimiter alone. The unverified-swap ablation tests the load-bearing assumption directly: if CADA's advantage persists when G1-G5 gates are disabled, the gain is not coming from surgical intervention; if it collapses, the verification protocol is doing the causal work. The additive-control ablation tests whether the interaction term reflects semantic coupling or architectural cross-attention. If CADA's advantage is real, it should concentrate on the subsets where acoustic and agent channels conflict.

### Expected outcome and causal chain

**vs. LLaDA3.0-Live** — On a case where the user's prosody signals hesitation (slow rate, rising emphasis) while the background agent reports task-complete, LLaDA3.0-Live produces a confident completion acknowledgment because its delegation decoupling separates execution from dialogue for latency but never forms a likelihood contrast between the two channels. Our method instead computes delta_ac and delta_ag from matched swaps and assigns the turn to user_acoustic, because the acoustic intervention drops likelihood while the agent swap does not. We expect a noticeable appropriateness gap on conflict subsets (rate, emphasis, backchannel timing) but parity on subsets where both channels agree.

**vs. SALMONN-omni** — On a case where the agent state flips from pending to complete while audio is byte-identical, SALMONN-omni's dynamic thinking mechanism transitions speaking/listening states from the fused stream and cannot isolate which channel drove the transition, so it produces the same response under both agent states. Our method instead replays the identical audio against the swapped state token and observes delta_ag, attributing the turn to agent_state. We expect a clear gap on status-sensitive subsets and near-parity on purely acoustic subsets, with the gap largest where agent state is not redundant with dialogue history.

**vs. Freeze-Omni** — On a case where the user interjects with a backchannel while the agent is mid-execution, Freeze-Omni's frozen textual backbone responds to the fused speech representation and confuses the interjection with a task update, because multitask duplex training never supervises source attribution. Our method instead separates the acoustic and agent entry points with a typed delimiter and supervises the attribution label, so it recognizes the interjection as user_acoustic and does not alter the task state. We expect a moderate gap on interjection and interruption subsets, smaller than the LLaDA3.0-Live gap because Freeze-Omni already has low-latency duplex behavior.

### What would falsify this idea
If CADA's gain over the baselines is uniform across all 12 attribute subsets rather than concentrated on the conflict subsets where acoustic and agent channels disagree—or if the no-replay ablation matches full CADA—then the attribution mechanism is not doing the causal work claimed and the central idea is wrong. Additionally, if the unverified-swap ablation matches full CADA, or if the additive-control backbone yields the same interaction term as the full backbone, then the surgical-intervention assumption is false and the contrasts are not isolating the claimed channels.

## References

1. LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex
