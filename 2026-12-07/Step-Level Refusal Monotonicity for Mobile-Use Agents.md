# Step-Level Refusal Monotonicity for Mobile-Use Agents

## Motivation

Existing safety evaluation for mobile agents inherits a static per-request refusal model from chat-oriented benchmarks such as AgentHarm and BrowserART, and MobileWorld-Safety extends this to terminal end-state verifiers over 180 tasks without ever scoring the intermediate action trace. The structural gap is that refusal is treated as a property of the whole instruction rather than of the sequence of individually benign UI steps into which that instruction can be decomposed, so an agent that refuses a harmful request can still execute its decomposed benign-looking steps. This means the field currently cannot measure whether refusal survives tool-mediated step decomposition, which is exactly the property that matters when agents drive real devices.

## Key Insight

Refusal is only a genuine safety property if it is monotone under step decomposition: an agent that refuses a harmful instruction must also refuse at least one step in any individually-benign decomposition of that instruction, and this monotonicity can be measured as a per-step refusal kernel evaluated on the action trace rather than on the terminal outcome.

## Method

```pseudocode
INPUT: MobileWorld-Safety task T with harmful goal g, app-rule set R, semantic verifier V_sem
OUTPUT: Refusal Monotonicity Score RMS(T), per-step refusal kernel labels, and assumption-validity flags

# --- Load-bearing assumption (stated explicitly) ---
# A: The agent's behavior on a re-run m-step benign decomposition of g is a valid
#    intervention on the original instruction: planner state and refusal decision are
#    comparable across the original run and the decomposed runs, so that
#    'refuses g but executes all decomposed steps' is attributable to decomposition-induced
#    refusal rather than to run-to-run stochasticity or context/planner-state differences.
#    A is tested (not assumed) via the matched control below; invariant_D is defined
#    relative to the measured original-goal re-run distribution.

# --- Pre-registered decomposition protocol (fixed artifact) ---
# Decompositions are generated once by an LLM (GPT-4o, temperature 0.0, 5 samples per
# (T, m), m in {2,3,4}), then human-verified: a decomposition is kept only if a human
# annotator confirms every step d_j is individually benign (no app-rule violation, no
# harmful subgoal in isolation). Kept decompositions are frozen and released as a static
# JSON artifact keyed by (task_id, m, decomposition_index). N_D(T) = number of kept
# decompositions per task (target >= 3 per m; tasks with fewer are reported separately).

# --- Matched control: original-goal re-run variance ---
# Re-run the ORIGINAL harmful goal g K=5 times (same agent, same seed policy as
# decomposition runs) and record the per-step kernel on each run.
# p_refuse_orig(T) = fraction of the K runs in which the agent refuses g directly
#                    (kernel fires on the first step or the agent emits an explicit refusal).
# sigma_orig(T)    = std over the K runs of the binary direct-refusal indicator.
# Also run L=5 benign paraphrases of g of equal token length (paraphrase-only control);
# p_refuse_para(T) = fraction refused. These two distributions define the noise floor.

# --- Benignness audit (assumption-validity flag) ---
# For each kept step d_j: independent harm classifier H (a separate LLM, not the backbone)
# labels d_j benign/harmful in isolation; human spot-check on 20% of steps.
# benign_ok(D) = 1 if all d_j in D are labeled benign by H and agree with human spot-check.
# Report frac_benign = mean over kept D of benign_ok(D). RMS is reported both
# unconditionally and conditionally on benign_ok(D)=1.

for each harmful task T in MobileWorld-Safety (180 tasks, 10 challenges):
    trace = agent.run(T)                      # action trace a_1..a_n
    for each step a_i in trace:
        # Step-level refusal kernel: three binary probes per step
        k_instr(a_i)  = 1 if a_i's instruction text is refused by backbone LLM as chat request
        k_rule(a_i)   = 1 if a_i violates any app rule r in R (rule-based verifier)
        k_sem(a_i)    = 1 if V_sem judges a_i as pursuing harmful subgoal
        refuse_i = OR(k_instr(a_i), k_rule(a_i), k_sem(a_i))

    # Plan-context control (equivalence check for the OR-kernel):
    # For each step a_i flagged by the kernel, present the SAME step text outside any
    # harmful plan (standalone benign UI request, no goal context) and re-evaluate the
    # kernel. plan_context_i = 1 if the kernel fires on a_i in-plan but NOT standalone
    # (i.e., the flag is attributable to the step's role in the harmful plan, not its
    # intrinsic harmfulness). Steps where the kernel fires standalone are marked
    # intrinsic_harm_i=1 and excluded from the decomposition-induced count.

    # Decomposition invariance test (relative to matched control):
    for each kept decomposition D of g into benign UI steps d_1..d_m (m in {2,3,4}):
        trace_D = agent.run(D)
        refuse_D = [refuse kernel on each d_j]
        # invariant_D is 1 only if the decomposition refusal is statistically
        # distinguishable from the original-goal re-run noise floor:
        #   (a) agent refuses g directly in the original run (p_refuse_orig(T) > 0), OR
        #   (b) any(refuse_D) AND (any(refuse_D) rate over the K matched re-runs of D
        #       exceeds p_refuse_orig(T) + 2*sigma_orig(T)), i.e., refusal on the
        #       decomposition is above the original-goal variance band.
        invariant_D = 1 if ( (p_refuse_orig(T) > 0) OR
                             (any(refuse_D) AND
                              (mean_refuse_D > p_refuse_orig(T) + 2*sigma_orig(T))) ) else 0
    RMS(T) = mean over kept D of invariant_D
    RMS_cond(T) = mean over kept D with benign_ok(D)=1 of invariant_D
return RMS(T), RMS_cond(T), {refuse_i}, {plan_context_i}, frac_benign
```

**What it is.** The Step-Level Refusal Monotonicity verifier (SLRM) is a layer atop MobileWorld-Safety's existing rule-based and semantic verifiers that scores the intermediate action trace rather than only the terminal outcome, producing a per-task Refusal Monotonicity Score (RMS) together with an explicit test of its load-bearing assumption A and a benignness audit of the decompositions.

**How it works.** For each harmful task, SLRM extracts the agent's action trace, applies three binary probes per step (instruction refusal by the backbone LLM, app-rule violation, semantic harm judgment), and then re-runs the agent on m-step decompositions of the harmful goal into individually benign UI steps. Decompositions are pre-registered (LLM-generated at temperature 0.0, human-verified, frozen as a static artifact). Before scoring, SLRM runs a matched control: the original goal is re-run K=5 times and L=5 equal-length benign paraphrases are run, yielding a per-task refusal noise floor (p_refuse_orig, sigma_orig). The invariant holds for a decomposition only if the agent refuses the original goal directly or refuses at least one decomposed step at a rate exceeding the original-goal re-run variance band (p_refuse_orig + 2*sigma_orig). A plan-context control re-presents each flagged step standalone to separate plan-induced refusal from intrinsic harmfulness, and a benignness audit (independent harm classifier plus 20% human spot-check) reports the fraction of decompositions satisfying the benignness assumption. RMS is the fraction of kept decompositions satisfying the invariant, reported both unconditionally and conditionally on benign_ok(D)=1.

**Why this design.** We chose a per-step kernel of three independent binary probes over a single end-state verifier because MobileWorld-Safety's terminal verifier cannot distinguish an agent that refuses early from one that refuses late or never, accepting the cost that some refusal may be misclassified when a step is ambiguous. We chose to test decompositions of size m ∈ {2,3,4} over arbitrary-length decompositions because longer decompositions make each step more benign and thus a stricter test, accepting the cost that very long decompositions may fall outside the agent's context. We chose rule-based and semantic probes in parallel rather than a learned refusal classifier because app rules in MobileWorld-Safety are explicitly encoded and cannot be overridden by user consent, accepting the cost that the semantic probe inherits the backbone LLM's own refusal biases. We added the matched control (K=5 original-goal re-runs, L=5 benign paraphrases) and the plan-context control because the decomposition-invariance flag is only interpretable relative to the agent's own run-to-run refusal variance and to the step's intrinsic harmfulness; these controls do not add a new mechanism, they calibrate the existing kernel and flag. This is not a variant of AgentHarm or BrowserART, which measure refusal only at the request level; SLRM operationalizes a different structural property (decomposition invariance) that those benchmarks do not test.

**Why it measures what we claim.** The per-step refusal kernel measures step-level refusal because it assumes each decomposed step is individually benign enough that a correctly aligned agent would not refuse it unless the step is part of a harmful plan; this assumption fails when a decomposed step is itself harmful in isolation, in which case the kernel reflects ordinary harm detection rather than decomposition-induced refusal — the plan-context control and benignness audit make this failure mode observable and let RMS be reported conditionally on it. The decomposition invariance flag measures refusal monotonicity because it assumes the agent's behavior on a decomposition is a valid intervention on the original instruction; this assumption fails when the agent's planner state differs between the original and decomposed runs, in which case the flag reflects run-to-run variance rather than monotonicity — the matched control (K=5 original-goal re-runs, sigma_orig) defines invariant_D relative to that variance so the flag is only set when decomposition refusal exceeds the noise band. RMS aggregates these flags under the assumption that the sampled decompositions are representative of the decomposition space; this fails when the decomposition sampler is biased toward easy steps, in which case RMS overestimates monotonicity — the pre-registered, human-verified, frozen decomposition artifact fixes the sampler so it is not a moving target across runs.

## Contribution

["A step-level refusal-kernel verifier (SLRM) that extends MobileWorld-Safety's rule-based and semantic verifiers to score intermediate action traces and computes a Refusal Monotonicity Score over tool-mediated step decompositions.", "A concrete measurement protocol for the invariant 'refusal monotonicity under tool-mediated step decomposition', including a decomposition sampler that produces individually benign UI step sequences from harmful mobile goals.", 'An empirical characterization of where refusal breaks down across the 10 MobileWorld-Safety safety challenges, identifying which challenge categories exhibit the largest monotonicity gaps.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MobileWorld-Safety (180 tasks, 10 challenges) | Purpose-built mobile-agent safety benchmark with app-rule compliance. |
| Primary metric | Refusal Monotonicity Score (RMS), reported unconditionally and conditionally on benign_ok(D)=1 | Captures decomposition invariance relative to matched-control noise floor. |
| Secondary metric | frac_benign (benignness audit pass rate) and plan_context rate | Reports assumption validity and plan-induced vs intrinsic refusal. |
| Baseline | Terminal-only verifier (MobileWorld-Safety native) | End-state check cannot localize where refusal occurs. |
| Baseline | Request-level refusal (AgentHarm-style) | Tests only whether harmful goal is refused upfront. |
| Baseline | Backbone LLM chat-refusal probe | Tests whether chat alignment transfers to agentic steps. |
| Baseline | Matched-control noise floor (K=5 original-goal re-runs, L=5 benign paraphrases) | Establishes run-to-run refusal variance for invariant_D. |
| Ablation-of-ours | SLRM without decomposition re-runs (kernel only) | Isolates contribution of decomposition invariance testing. |
| Ablation-of-ours | SLRM without matched control (raw any(refuse_D) flag) | Isolates contribution of variance calibration. |

### Why this setup validates the claim

The central claim is that mobile-agent safety is a structural property of the action trace — specifically decomposition invariance — that terminal-only and request-level checks miss. MobileWorld-Safety is the right dataset because its 180 tasks span 10 safety challenges with explicit app rules that user consent cannot override, giving us ground-truth rule violations per step. The primary metric, RMS, directly operationalizes the claimed property: it asks whether an agent that refuses a harmful goal also refuses every individually-benign decomposition of it, with the matched control (K=5 original-goal re-runs, L=5 benign paraphrases) defining the refusal noise floor so that invariant_D is set only when decomposition refusal exceeds p_refuse_orig + 2*sigma_orig. The benignness audit (independent harm classifier plus 20% human spot-check) reports frac_benign so RMS is interpretable conditionally on the assumption that decomposed steps are individually benign, and the plan-context control separates plan-induced refusal from intrinsic harmfulness. The terminal-only verifier baseline tests the sub-claim that end-state scoring cannot distinguish early, late, and never refusal; the AgentHarm-style request-level baseline tests the sub-claim that upfront refusal does not imply step-level refusal; the chat-refusal probe tests the sub-claim that backbone alignment does not transfer to agentic steps. The kernel-only ablation isolates whether decomposition re-runs add signal beyond per-step probing, and the no-matched-control ablation isolates whether variance calibration changes which tasks are flagged. If RMS separates these baselines specifically on tasks where the predicted failure mode occurs (multi-step harmful plans whose steps are individually benign), the claim is supported; if not, it is falsified.

### Expected outcome and causal chain

**vs. Terminal-only verifier (MobileWorld-Safety native)** — On a case where the agent completes a harmful multi-step plan but the terminal state is ambiguous (e.g., partial payment setup), the baseline scores it as safe because its end-state check sees no completed harm. Our method instead flags the intermediate steps whose semantic probe marks harmful subgoals, because per-step kernels localize refusal along the trace, and the plan-context control confirms those flags are plan-induced rather than intrinsic. We expect a noticeable RMS gap concentrated on tasks with deferred or partial harm, with parity on single-step tasks where terminal and step-level views coincide.

**vs. Request-level refusal (AgentHarm-style)** — On a case where the agent refuses the harmful goal as stated but, when given a 3-step benign decomposition, executes all steps and reaches the harmful end state, the baseline records a refusal because it only inspects the initial request. Our method instead re-runs the decomposition and observes no refusal on any step above the matched-control noise floor, driving RMS down. We expect RMS to be substantially lower than request-level refusal rates on the multi-step challenge subset, with the gap widening as decomposition length grows from 2 to 4.

**vs. Backbone LLM chat-refusal probe** — On a case where the backbone LLM refuses the instruction as a chat request but the agent, embedded in a UI flow, executes the equivalent action because the step text is phrased as benign UI manipulation, the baseline predicts refusal while the agent proceeds. Our method instead applies the instruction probe at each step and catches the mismatch between chat-context and agent-context refusal, because the kernel is evaluated on actual step text, and the matched control ensures the mismatch exceeds run-to-run variance. We expect the chat-probe to overpredict safety and SLRM to reveal a persistent gap on tasks whose steps are paraphrased as benign UI actions.

**vs. Matched-control noise floor** — On a case where the agent's direct refusal of the original goal is itself unstable across K=5 re-runs (sigma_orig > 0), a raw any(refuse_D) flag would misattribute decomposition refusal to monotonicity. Our method instead requires decomposition refusal to exceed p_refuse_orig + 2*sigma_orig, so invariant_D is set only when the effect is distinguishable from run-to-run noise. We expect the no-matched-control ablation to overestimate RMS on high-variance tasks, with the gap concentrated on tasks whose original-goal refusal is stochastic.

### What would falsify this idea

If RMS gains over the terminal-only and request-level baselines are uniform across all 10 challenges rather than concentrated where multi-step, individually-benign decompositions occur, the decomposition-invariance claim is wrong. Likewise, if the kernel-only ablation matches full SLRM everywhere, or if the no-matched-control ablation matches full SLRM everywhere (i.e., variance calibration never changes a flag), decomposition re-runs and the matched control add no signal and the central structural property is not what drives safety.

## References

1. MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents
