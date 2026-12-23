# Revision-Calibrated Vision-Language-Action Policies with Situated Feedback Transitions

## Motivation

Vision-language-action models are increasingly conditioned on planner-generated text, and controlled studies show that such context can improve success substantially—training on full outputs from 9B and 27B planners improves success by 15 to 35 points on seven RoboMME tasks—yet the planner-VLA interface is exercised only with static text. Hierarchical systems such as Hi Robot incorporate situated feedback by re-querying a high-level vision-language model and issuing a new step, but they do not characterize how the low-level action distribution changes when the conditioning text is revised mid-execution, so correction invariance and calibration under revision remain unestablished. The root cause is that existing VLA training objectives treat planner text as a fixed input token sequence, providing no supervision for the transition between the pre-revision and post-revision action distributions and no mechanism to keep the policy calibrated when an out-of-distribution revision arrives.

## Key Insight

A VLA's action distribution under a mid-execution revision is calibrated if and only if the revision is represented as an explicit transition between two conditioning states whose action distributions are trained to satisfy a local consistency constraint, so calibration becomes a property of the transition operator rather than of the individual text-conditioned policy.

## Method

**What it is.** We introduce **REVISE-VLA**, a closed-loop planner-VLA interface in which a situated-feedback controller emits typed text revisions during action execution and the VLA is trained on corrective-text transitions so that its action distribution remains calibrated under revision. Inputs are the current observation $o_t$, the active planner text $c_t$, a situated-feedback event $f_t$ (e.g., a human utterance, a contact failure flag, or a visual mismatch signal), and the previous action chunk $a_{t-1:t+k}$; outputs are a revised text $c'_t$, a revised action chunk $a'_{t:t+k}$, and two scalar diagnostics: the action-distribution divergence $D_t$ and the recovery latency $L_t$.

**Load-bearing assumption (stated explicitly).** The method assumes that a typed, single-level text revision emitted by the deterministic rule-based controller is a valid controlled intervention on the VLA's conditioning state, so that the KL divergence between the pre- and post-revision action distributions measures the policy's revision calibration rather than controller-induced text perturbation. This assumption is not taken on faith: it is bounded by a controller-validity gate $g_i \in [0,1]$ estimated per revision (a held-out probe that predicts the typed context level from the text delta, plus a matched paraphrase-only control pair with $w=0$), and $L_{trans}$ and $D_t$ are weighted or masked by $g_i$. The calibration target is defined relative to the matched paraphrase-only control, so $D_t$ is reported as excess divergence over the paraphrase baseline rather than raw KL. The frozen-encoder channel is verified by a linear probe on the text-conditioned features to confirm that they shift with the typed level; if the probe shows collapse, a small adapter on the vision-language encoder is enabled for the revision vocabulary.

**How it works.**

```pseudocode
# Phase 1: Revision data generation (offline)
for each demonstration trajectory tau in D:
    c_0 = planner_text(tau)                      # 9B or 27B planner output, full text
    for each feedback event f_i in tau:
        c_i = controller_revise(c_{i-1}, f_i, o_i)   # typed revision: {perception, knowledge, memory, prediction}
        record transition (o_i, c_{i-1}, f_i, c_i, a_i)
    # counterfactual pair: same observation, pre/post revision
    pair (o_i, c_{i-1}, c_i, a_i^pre, a_i^post)
    # matched paraphrase-only control: same length/format, no semantic change, w=0
    pair (o_i, c_{i-1}, c_i^para, a_i^pre, a_i^para)

# Phase 2: Transition-consistent VLA training
for each minibatch of transitions:
    h_pre  = VLA_encode(o_i, c_{i-1})            # frozen vision-language encoder (or + small adapter if probe collapses)
    h_post = VLA_encode(o_i, c_i)                # same encoder, revised text
    mu_pre, sigma_pre   = action_head(h_pre)     # Gaussian action chunk
    mu_post, sigma_post = action_head(h_post)
    L_bc     = -log N(a_i | mu_post, sigma_post) # behavior cloning on revised text
    L_trans  = KL( N(mu_pre, sigma_pre) || N(mu_post, sigma_post) ) * w(c_{i-1}, c_i) * g_i
               # w = 1 if revision is semantically non-trivial, 0 if paraphrase-only
               # g_i = controller-validity gate in [0,1] from held-out typed-level probe
    L_cal    = | E[a|h_post] - a_i^post | / (sigma_post + eps)   # z-score calibration
    L = L_bc + lambda_trans * L_trans + lambda_cal * L_cal
    update action_head only; encoder frozen (adapter enabled only if probe collapses)

# Phase 3: Closed-loop deployment
at each control step t:
    a_t = sample(N(mu_post, sigma_post))         # action chunk
    if feedback event f_t detected:
        c_t = controller_revise(c_{t-1}, f_t, o_t)
        g_t = controller_validity_gate(c_{t-1}, c_t, f_t)   # held-out probe score
        D_t = KL( N(mu_pre, sigma_pre) || N(mu_post, sigma_post) ) - D_para   # excess over paraphrase control
        execute a_t; record L_t = steps until success criterion or re-revision
```

Hyperparameters: $\lambda_{trans}=0.5$, $\lambda_{cal}=0.1$, action chunk length $k=8$, revision weight $w\in\{0,1\}$ assigned by a typed-revision classifier over the four context levels (perception, knowledge, memory, prediction), controller-validity gate $g_i$ from a held-out probe trained on 512 held-out feedback events (accuracy reported), and paraphrase-control divergence $D_{para}$ computed from the matched paraphrase-only pairs. The controller is a deterministic rule set over the typed feedback event: it rewrites only the context level named by the event, leaving other levels unchanged, which makes the pre/post pair a controlled intervention rather than an arbitrary paraphrase.

**Why this design.** We chose a typed revision controller over an unconstrained LLM re-planner because the latter confounds the effect of revision with the effect of paraphrase length and format, which prior context-conditioning work shows are not free; accepting the cost that revisions are restricted to four context levels and may miss compound feedback. We chose to freeze the vision-language encoder and train only the action head because layer-wise probing of VLAs shows that useless text is carried into action prediction, so updating the encoder on revision pairs would entangle semantic alignment with transition consistency; accepting the cost that the encoder cannot adapt to domain-specific revision vocabulary, mitigated by the linear-probe check and optional small adapter. We chose a KL transition loss between pre- and post-revision action distributions over a simple consistency penalty on the revised output alone because calibration under revision is a property of the transition operator, not of a single conditioned policy; accepting the cost that the loss requires paired pre/post encodings at training time. This is not a variant of RACER's supervisor-actor scheme: RACER generates failure-recovery trajectories and language annotations for an actor, whereas REVISE-VLA supervises the *transition* between two conditioning states and measures the divergence and latency of that transition, a quantity RACER never defines.

**Why it measures what we claim.** The action-distribution divergence $D_t = \mathrm{KL}(N(\mu_{pre},\sigma_{pre})\|N(\mu_{post},\sigma_{post})) - D_{para}$ measures revision sensitivity because the typed controller changes exactly one context level, so under the assumption that a single-level typed revision is a valid intervention on the conditioning state, $D_t$ is equivalent to the policy's response to that intervention; this assumption fails when the feedback event is mis-typed or when the revision silently alters an untyped level, in which case $D_t$ reflects controller noise rather than policy calibration—bounded by the controller-validity gate $g_t$ and the paraphrase control $D_{para}$. The recovery latency $L_t$ measures correction invariance because under the assumption that the success criterion is reached only after the revised action distribution dominates the pre-revision one, $L_t$ is equivalent to the time for the policy to re-converge; this assumption fails when task success is delayed by environment dynamics independent of the policy, in which case $L_t$ reflects task difficulty rather than calibration. The transition-consistency loss $L_{trans}$ measures calibrated revision because under the assumption that semantically non-trivial revisions should produce bounded but non-zero distributional change, $L_{trans}$ is equivalent to the policy's adherence to that bound; this assumption fails when a revision is semantically trivial but lexically large, in which case $L_{trans}$ penalizes harmless paraphrase—mitigated by the $w=0$ paraphrase control and the gate $g_i$.

## Contribution

(1) REVISE-VLA, a closed-loop planner-VLA interface and training objective that represents mid-execution text revisions as explicit transitions between conditioning states and supervises action-distribution consistency across the transition. (2) A typed revision controller and revision-transition dataset generation pipeline that produces controlled pre/post conditioning pairs across four context levels, enabling measurement of action-distribution divergence and recovery latency after correction. (3) An empirical characterization of how VLA action distributions respond to mid-execution revisions, including the relationship between transition-consistency training and post-revision calibration.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboMME tasks with situated feedback events (single RoboMME subset for first experiment; 9B planner only; 27B planner and full benchmark reserved for follow-up) | Matches revision-triggering feedback regime studied by prior work |
| Primary metric | Success rate under feedback-triggered revisions | Directly reflects recovery after conditioning change |
| Secondary metric | Excess divergence $D_t$ over matched paraphrase control, and recovery latency $L_t$ | Separates semantic revision from lexical surface change |
| Baseline | Instruction-only VLA conditioning | Tests whether revision transitions add value beyond static text |
| Baseline | Full-text LLM replanner conditioning | Tests whether typed single-level revisions beat unconstrained rewrites |
| Baseline | Hi Robot hierarchical VLA | Tests against existing situated-feedback hierarchy |
| Baseline | Same paired $(o_i, c_{i-1}, c_i)$ data with only $L_{bc}$, no $L_{trans}$ | Isolates transition operator from extra revision data |
| Ablation-of-ours | REVISE-VLA without KL transition loss | Isolates transition-consistency contribution |
| Ablation-of-ours | REVISE-VLA with controller-validity gate $g_i$ set to 1 (no gating) | Bounds the controlled-intervention assumption |
| Calibration audit | Typed-revision classifier accuracy on 512 held-out feedback events; report how mis-typing affects $D_t$ and $L_{trans}$ | Empirically bounds the controlled-intervention assumption |
| Backbone check | Run on at least two VLA backbones (diffusion/flow-matching action expert and discrete-token VLA) | Tests whether transition loss transfers across architectures |

### Why this setup validates the claim

The central claim is that supervising the *transition* between pre- and post-revision conditioning states yields a VLA whose action distribution stays calibrated when situated feedback rewrites the planner text. Instruction-only conditioning tests the sub-claim that revision handling matters at all: if static text already suffices, revision training adds nothing. Full-text LLM replanning tests the sub-claim that typed, single-level revisions are a cleaner intervention than unconstrained rewrites, which prior context-conditioning work shows confound effect with paraphrase length and format. Hi Robot tests whether an existing hierarchical situated-feedback system already captures the benefit. The paired-data-only baseline (same $(o_i, c_{i-1}, c_i)$ pairs, only $L_{bc}$, no $L_{trans}$) isolates the transition operator from the revision data itself: any gain that survives only with the transition term is attributable to transition supervision rather than to extra revision examples. The no-gating ablation and the calibration audit bound the load-bearing assumption that a typed revision is a valid controlled intervention: if the held-out typed-level probe is accurate and gating does not change results, the intervention framing holds; if mis-typing degrades $D_t$ and $L_{trans}$, the assumption is empirically bounded rather than assumed. Success rate under feedback-triggered revisions is the right primary metric because the predicted effect is specifically about behavior after a conditioning change; a metric averaged over all steps would dilute the signal with unaffected intervals. Running on two backbones checks that the transition loss is not tied to one architecture.

### Expected outcome and causal chain

**vs. Instruction-only VLA conditioning** — On a case where a contact failure flag arrives mid-chunk and the instruction text cannot express the needed correction, the baseline produces the same action chunk it would have produced without the flag because its conditioning state never changes. Our method instead emits a typed revision at the named context level and re-encodes the observation under the revised text, because the action head was trained on exactly such pre/post transitions. We expect a noticeable gap concentrated on feedback-triggered intervals, with near-parity on intervals lacking feedback events.

**vs. Full-text LLM replanner conditioning** — On a case where a short feedback event triggers a long re-planner rewrite, the baseline produces large, poorly bounded action-distribution shifts because paraphrase length and format change alongside content. Our method instead rewrites only the context level named by the event, so the pre/post pair is a controlled intervention, and the KL transition loss bounds the resulting shift. We expect our method to show smaller excess divergence $D_t$ over the paraphrase control with equal or better success, and the baseline's advantage to erode as rewrites lengthen.

**vs. Hi Robot hierarchical VLA** — On a case where feedback arrives during execution of a multi-step task, the baseline produces a re-planned high-level command but no explicit calibration of the low-level action distribution across the conditioning change. Our method instead supervises the transition operator directly and records divergence and latency at each revision. We expect comparable success on simple feedback but a clearer advantage on compound, mid-chunk corrections where the conditioning state changes repeatedly.

**vs. Paired-data-only baseline (same $(o_i, c_{i-1}, c_i)$ pairs, only $L_{bc}$, no $L_{trans}$)** — On a case where the same revision examples are available but the transition term is absent, the baseline learns the revised-text policy but has no supervision on the pre/post distributional change. Our method adds $L_{trans}$ weighted by $w$ and the controller-validity gate $g_i$. We expect the gap to appear specifically on feedback-triggered intervals and to shrink when $g_i$ is low (mis-typed events), confirming that the transition term—not the extra data—drives the gain.

### What would falsify this idea

If the gain over instruction-only conditioning is uniform across feedback-triggered and feedback-free intervals rather than concentrated where revisions occur, the transition-supervision claim is wrong. If removing the KL transition loss leaves success and excess divergence unchanged, or if the paired-data-only baseline matches our method, the central mechanism is not doing the work we attribute to it. If the held-out typed-level probe shows low accuracy and mis-typing strongly degrades $D_t$ and $L_{trans}$, the controlled-intervention assumption is empirically bounded and the calibration claim must be restricted to well-typed revisions.

## References

1. What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models
2. Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models
3. Probing a Vision-Language-Action Model for Symbolic States and Integration into a Cognitive Architecture
4. Cognitive LLMs: Towards Integrating Cognitive Architectures and Large Language Models for Manufacturing Decision-making
5. Is Bigger and Deeper Always Better? Probing LLaMA Across Scales and Layers
6. RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
7. RACER: Rich Language-Guided Failure Recovery Policies for Imitation Learning
