# Cross-Stage Provenance Ledgers and Approval-Token Algebra for Team-Agent Workflows

## Motivation

The Team Agents survey (E1) formalizes six team-agent themes—information sharing, team memory, planning, execution, privacy governance, and verification—but treats them as a comparison taxonomy, implicitly assuming that stage-local mechanisms compose; it explicitly notes that without cross-stage governance agents can lose attribution and approval status, leak private context across channels, and shift checking and repair onto humans. Because each theme is evaluated at its own stage boundary, no shared object carries approval authority or verification evidence across a memory write, a permission check, a delegated execution action, or a reused feedback result, so a locally valid stage transition can silently invalidate an earlier approval or detach a verification result from the artifact it verified. This is a structural gap: the survey's taxonomic comparison cannot detect cross-stage invalidation because it never defines a cross-stage invariant, and the surrounding multi-agent planning and coordination work (E2–E7) likewise optimizes within-stage behavior without a transferable approval/provenance object.

## Key Insight

If every requirement approval, memory write, execution action, and verification result is represented as an immutable token whose validity is defined by a small set of transfer and delegation rewrite rules, then attribution and approval status are preserved across shared-state updates and feedback reuse exactly when a compositional closure invariant—every live artifact's token set is derivable from its parents' token sets by the allowed rules—holds at each stage boundary, making cross-stage soundness a checkable ledger property rather than an assumption about stage-local mechanisms.

## Method

## TAL-PL (Token Algebra Ledger for Provenance)

**(A) What it is.** TAL-PL is a cross-stage provenance and approval mechanism for multi-user team-agent workflows. Its inputs are the workflow's stage events (requirement approvals, team-memory writes, planning allocations, execution actions, privacy/permission decisions, verification results, and feedback-reuse events) emitted by any of the survey's six themes; its outputs are a per-artifact token set, a ledger of immutable token edges, and a stage-boundary conformance verdict (CLOSE / VIOLATION with the offending edge).

**Load-bearing assumption (stated explicitly).** TAL-PL's closure invariant is a property of the ledger, not of the workflow: it is equivalent to actual approval lineage and approval-status soundness only under the premise that every authority-relevant shared-state mutation and every stage event is emitted as a ledger token with complete, unforgeable parent IDs. TAL-PL therefore does not assume this premise silently; it enforces it operationally through three concrete checks in the pseudocode below — (i) a hash-chained state commitment per artifact that turns any unlogged shared-state mutation into an explicit `UNRECORDED_WRITE` violation, (ii) an explicit `UNATTRIBUTED` token class that blocks commit when parent IDs are missing, and (iii) a `REUSE` rule that requires re-verification on any content change rather than resting on textual hash equality alone. Where these checks fire, the verdict reflects a detected ledger gap rather than a silently passing workflow.

**(B) How it works.**

```pseudocode
# Token = (id, kind, issuer, subject_artifact, payload_hash,
#          parents: set[token_id], authority: set[principal],
#          scope: set[channel], status: {valid, revoked, superseded, unattributed})
# kinds: REQ_APPROVAL, MEMORY_WRITE, PLAN_ALLOC, EXEC_ACTION,
#        PRIV_DECISION, VERIFY_RESULT, FEEDBACK_REUSE
# H = SHA-256 over canonical JSON (sorted keys, UTF-8, no whitespace)

ALLOWED_RULES = {
  TRANSFER:   child.parents subset of parents' subject_artifact lineage,
              child.authority subset of union(parent.authority),
              child.scope subset of intersection(parent.scope),
  DELEGATE:   child.authority subset of parent.authority minus revoked,
              requires explicit delegation edge signed by a principal in parent.authority,
  AGGREGATE:  child.payload_hash = H(sorted parent.payload_hashes),
  REVOKE:     status(parent)=revoked  =>  all descendants carrying parent.id are invalid,
  REUSE:      FEEDBACK_REUSE token must carry a VERIFY_RESULT parent whose
              subject_artifact hash equals the reused artifact's current hash;
              if the hash differs, the REUSE token is rejected and re-verification
              is required before any reuse read is served,
}

# Per-artifact state commitment: state_commit[a] = H(artifact_bytes(a) || ledger_head)
# Recomputed on every shared-state read and write; mismatch => UNRECORDED_WRITE.

on_stage_event(e, artifact a):
  T = mint_token(e)                      # immutable; hash-chained to ledger head
  if T.parents is empty and T.kind != REQ_APPROVAL:
      T.status = unattributed
      emit VIOLATION(T, UNATTRIBUTED); reject write to shared state
  if not rule_check(T, T.parents, ALLOWED_RULES):
      emit VIOLATION(T, failed_rule); reject write to shared state
  else:
      ledger.append(edge(T.parents -> T)); commit T to a.token_set
      state_commit[a] = H(artifact_bytes(a) || ledger_head)

at_stage_boundary(theme, a):
  # CLOSE invariant: every live token on a is reachable from a's
  # requirement-approval roots via ALLOWED_RULES, and no revoked ancestor
  if state_commit[a] != H(artifact_bytes(a) || ledger_head):
      return VIOLATION(UNRECORDED_WRITE)
  for t in live_tokens(a):
      if t.status == unattributed: return VIOLATION(t, UNATTRIBUTED)
      if not derivable(t, roots(a), ALLOWED_RULES): return VIOLATION(t)
      if has_revoked_ancestor(t): return VIOLATION(t)
  return CLOSE

on_shared_state_update(a, delta):
  # hash-diff the artifact; any token whose subject_artifact hash changed
  # is marked superseded and its VERIFY_RESULT descendants are invalidated
  for t in tokens_subject_to(a, delta):
      supersede(t); invalidate_descendants(t)
  state_commit[a] = H(artifact_bytes(a) || ledger_head)
```

A small hyperparameter table fixes the ledger's operational constants: hash function H = SHA-256 over canonical JSON; revocation propagation depth = full transitive closure (no cutoff); boundary check runs after every commit to shared state and before any feedback-reuse read; delegation signatures are required for any authority increase and are stored as ledger edges, not as mutable fields; state-commitment recomputation runs on every shared-state read and write; missing parent IDs on any non-root token kind are classified `UNATTRIBUTED` and block commit.

**(C) Why this design.** We chose immutable, hash-chained tokens over mutable approval flags because mutable flags cannot distinguish an approval that was valid when issued from one that is stale after a shared-state update, accepting the cost of larger ledger storage and a supersession pass on every write. We chose explicit transfer/delegation rewrite rules over per-stage ad hoc permission checks because ad hoc checks (as in stage-local governance described in the survey's privacy theme) cannot express authority attenuation across stages, accepting that authors must annotate each stage event with parent token IDs. We chose a closure invariant checked at stage boundaries over end-of-workflow auditing because end-of-run checks cannot prevent an invalid action from already propagating into memory or execution, accepting the cost of synchronous boundary checks that can block a write. We chose full transitive revocation propagation over bounded-depth propagation because bounded depth leaves stale descendants live after a late revocation, accepting the cost of potentially expensive descendant invalidation on large shared-state graphs. We chose to make the ledger-completeness premise explicit and enforced (state commitments, `UNATTRIBUTED` blocking, re-verification on content change) rather than assumed, because a closure check over an incomplete ledger would return CLOSE on a workflow whose approval lineage is broken; this accepts the cost of a hash recomputation per shared-state access and of blocking writes whose parent IDs are absent. This is not a variant of AgentNet's decentralized RAG routing (E4) or ACC-Collab's actor-critic two-agent training (E2): those mechanisms optimize within-stage task allocation or collaboration policy and carry no transferable approval/provenance object, whereas TAL-PL's load-bearing object is a cross-stage token whose validity is defined by rewrite-rule closure, a property neither system represents or checks.

**(D) Why it measures what we claim.** The ledger's `derivable(t, roots, ALLOWED_RULES)` check measures **attribution and approval-status preservation** because the assumption that a token is reachable from requirement-approval roots by allowed transfer/delegation/aggregate rules is equivalent to the claim that the artifact's current authority descends from an explicit human approval; this assumption fails when a stage emits a token whose parent IDs were omitted or forged, in which case the check reflects ledger completeness rather than true approval lineage — which is why omitted parent IDs are now classified `UNATTRIBUTED` and block commit rather than being accepted. The `has_revoked_ancestor(t)` check measures **approval-status soundness after shared-state updates** because the assumption that revocation is propagated to full transitive closure is equivalent to the claim that no live token depends on a revoked approval; this assumption fails when a shared-state update mutates an artifact without emitting a token edge, in which case the check reflects only the recorded graph and misses an unrecorded dependency — which is why the `state_commit[a]` equality check at the boundary surfaces such mutations as `UNRECORDED_WRITE` instead of returning CLOSE. The `REUSE` rule's equality between a VERIFY_RESULT parent's subject hash and the reused artifact's current hash measures **verification-evidence soundness under feedback reuse** because the assumption that hash equality is sufficient for the verification result to still apply is equivalent to the claim that the verified artifact content is unchanged; this assumption fails when a semantically equivalent but textually different rewrite occurs, in which case the metric reflects content identity rather than semantic validity — the rule therefore rejects reuse on any hash mismatch and requires re-verification rather than treating hash equality as semantic equivalence. The stage-boundary VIOLATION count measures **compositional closure** because the assumption that every live token is checked at each boundary is equivalent to the claim that no invalid token crosses a stage; this assumption fails when a stage writes outside the ledger, in which case the count reflects observed rather than actual violations — the `UNRECORDED_WRITE` check converts that failure mode from an invisible gap into an observed violation.

## Contribution

(1) TAL-PL, a cross-stage provenance ledger and approval-token algebra with explicit transfer, delegation, aggregation, revocation, and feedback-reuse rewrite rules that interoperate with all six themes of the Team Agents survey (E1). (2) A compositional closure invariant—every live artifact token is derivable from requirement-approval roots by allowed rules with no revoked ancestor—and a stage-boundary conformance checker that operationalizes it. (3) An event-log instrumentation protocol and violation taxonomy for evaluating attribution and approval-status preservation across shared-state updates and feedback reuse in multi-user team-agent workflows.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | TeamAgentGov-Bench: 240 synthetic multi-user workflows (40 per survey theme), 3–6 human principals per workflow, 8–20 stage events per workflow, event-type distribution 20% REQ_APPROVAL, 15% MEMORY_WRITE, 15% PLAN_ALLOC, 15% EXEC_ACTION, 10% PRIV_DECISION, 15% VERIFY_RESULT, 10% FEEDBACK_REUSE; ground-truth violation labels per boundary (CLOSE / VIOLATION + type) with 2 annotators, Cohen's κ reported; plus a 60-workflow replay subset derived from logged traces of an existing multi-agent framework (ChatDev/MacNet) | Multi-user stages with approvals, memory, execution, verification |
| Primary metric | Stage-boundary conformance (CLOSE / VIOLATION, with violation type: TRANSFER, DELEGATE, AGGREGATE, REVOKE, REUSE, UNATTRIBUTED, UNRECORDED_WRITE) | Directly tests closure and approval preservation |
| Baseline 1 | Stage-local governance | No cross-stage authority attenuation |
| Baseline 2 | AgentNet decentralized routing | No transferable approval/provenance object |
| Baseline 3 | ACC-Collab actor-critic team | Optimizes collaboration policy, not provenance |
| Baseline 4 | Best-effort token-emitting variants of Baselines 1–3 (same ledger, no rewrite rules) | Isolates rule set from ledger presence |
| Ablation-of-ours | TAL-PL without transitive revocation | Tests necessity of full revocation closure |
| Ablation-of-ours | TAL-PL without state-commitment check | Tests necessity of UNRECORDED_WRITE detection |
| Ablation-of-ours | TAL-PL without UNATTRIBUTED blocking | Tests necessity of missing-parent-ID rejection |
| Calibration | Tamper-injection sweep: drop or forge parent IDs at rate p ∈ {0, 0.05, 0.1, 0.2, 0.4}; measure VIOLATION recall and false-CLOSE rate vs. p | Quantifies the ledger-completeness assumption's failure mode |

### Why this setup validates the claim

The design pits TAL-PL's cross-stage token algebra against three mechanisms that each lack one load-bearing property: stage-local governance lacks authority attenuation across boundaries; AgentNet lacks a transferable approval object; ACC-Collab lacks provenance tracking entirely. Because those three baselines were never designed to emit provenance, a raw comparison would confound the absence of a ledger with the absence of rewrite rules; Baseline 4 (best-effort token-emitting variants of each baseline, sharing TAL-PL's ledger but not its TRANSFER/DELEGATE/AGGREGATE/REVOKE/REUSE rules) isolates the rule set as the causal factor. The dataset must contain interdependent human members with distributed knowledge, diverging goals, and asymmetric decision authority—exactly the setting the survey formalizes—and the 60-workflow replay subset ensures part of the benchmark is not purely synthetic. The primary metric, stage-boundary conformance, is the right detector because TAL-PL's central claim is compositional closure: every live token must be derivable from requirement-approval roots and free of revoked ancestors at each boundary. The tamper-injection sweep directly probes the load-bearing assumption: as parent-ID drop/forge rate p rises, a ledger-completeness-dependent method should show VIOLATION recall degrading and false-CLOSE rate rising, and the state-commitment and UNATTRIBUTED checks should convert those failures into observed violations rather than silent CLOSEs. Together these form a falsifiable test: if Baselines 1–3 match TAL-PL on boundary conformance, or if Baseline 4 matches TAL-PL, the claimed mechanism gap does not exist.

### Expected outcome and causal chain

**vs. Stage-local governance** — On a case where a requirement approval is attenuated through a planning allocation into an execution action, the baseline produces an execution token whose authority exceeds its parent approval because its per-stage checks cannot express cross-stage attenuation. Our method instead rejects the write at the boundary because the TRANSFER rule requires child authority to be a subset of parent authority. We expect a noticeable conformance gap concentrated on cross-stage delegation and transfer events, with parity on single-stage events where local checks suffice.

**vs. AgentNet decentralized routing** — On a case where a shared-state update mutates an artifact after a verification result was issued, the baseline produces a feedback-reuse action that cites stale verification because it carries no transferable approval or hash-bound verification object. Our method instead marks the artifact superseded and invalidates its VERIFY_RESULT descendants, blocking reuse until re-verification. We expect a gap concentrated on feedback-reuse-after-update events, with parity on routing and task-allocation events where provenance is irrelevant.

**vs. ACC-Collab actor-critic team** — On a case where a late revocation of a requirement approval occurs after memory writes and plan allocations have propagated, the baseline produces live downstream actions that depend on the revoked approval because its actor-critic loop optimizes collaboration policy without representing approval lineage. Our method instead propagates revocation to full transitive closure and flags every descendant as a VIOLATION at the next boundary. We expect a gap concentrated on late-revocation events, with parity on within-stage collaboration quality where policy optimization helps.

**vs. Best-effort token-emitting baselines (Baseline 4)** — Because these variants share TAL-PL's ledger and hash-chained edges but omit the rewrite rules, any remaining conformance gap is attributable to the rules themselves rather than to ledger presence. We expect Baseline 4 to close the gap on events where only edge recording matters (e.g., simple MEMORY_WRITE attribution) but to retain a gap on TRANSFER, DELEGATE, REVOKE, and REUSE events, where the missing rules permit authority escalation, stale verification reuse, and unpropagated revocation.

### What would falsify this idea

If TAL-PL's conformance advantage over stage-local governance and AgentNet is uniform across all event types rather than concentrated on cross-stage transfer, delegation, revocation, and feedback-reuse events, then the claimed mechanism gap is not what drives the effect. If the ablation without transitive revocation matches full TAL-PL on late-revocation cases, then full closure is unnecessary and the design's central cost is unjustified; if the tamper-injection sweep shows VIOLATION recall does not degrade with p or that state-commitment and UNATTRIBUTED checks do not convert unlogged writes into observed violations, then the ledger-completeness premise is not being enforced as claimed.

## References

1. Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance
