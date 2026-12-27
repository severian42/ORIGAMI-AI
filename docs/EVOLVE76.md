# Temporal Relational Intelligence · 7.6 alpha

A temporary exception can look exactly like a permanent change on the day you receive it. The useful measurement is **what should happen after the exception could have expired**.

[Offline example](../examples/temporal76/README.md) · [Results and regressions](EVOLVE76_RESULTS.md) · [Python source](../src/origami/evolve/temporal76.py)

## The three moving parts

1. **Read the request.** `TemporalReceiver` measures a frozen decoder before and after exchanging a pair of choices. A small, supervised readout predicts the response under two alternative defaults at three order numbers. No operation flag, account identifier, verifier result or current default enters this decision.
2. **Check the proposal.** `TemporalProposal.at(order)` interprets the learned path using a trusted counter. A durable prediction is an invitation to verify the change, including its target and effective order. A previous delivery alone cannot distinguish a temporary request from a lasting change.
3. **Change only the intended skill.** `TemporalBranches` pins an approved [7.4 preference skill](EVOLVE74.md). Each verified change trains a subject-specific version of that skill. Ordinary requests for other subjects continue to use their own versions. General chat bypasses preference weights. Never infer authority or the account identifier from untrusted text.

The base weights are frozen. The temporal head lives outside the decoder. The preference update is an actual, reversible change in the final MLP during inference. Nothing ships or modifies a live account.

## What to teach

Use two distinct single-token labels. For each message supply three pairs of independently checked answers. The first entry of a pair assumes default A and the other assumes B. For the table below, D means `(A, B)`, X means either `(A, A)` or `(B, B)` with the same X throughout. Different messages may have different targets.

| Learned kind | Now | Next | Second subsequent and later |
|---|---|---|---|
| once | X | D | D |
| twice | X | X | D |
| permanent | X | X | X |
| scheduled | D | X | X |
| usual | D | D | D |
| investigate | ask | ask | ask |
| preserve | hand off | hand off | hand off |

Use `("investigate",) * 2` or `("preserve",) * 2` in each cell of the last two rows. These are **11 allowed profiles**. The horizon after the second subsequent order is an assumption. A three-order exception and a permanent preference would look identical here. This version has no calendar, open-ended duration parser, historical correction ledger or automated conflict resolution. Reject unsupported timing or overlapping changes upstream. An already-executed transaction is never rewritten.

```python
from origami import EvidenceSkill, TemporalReceiver

with EvidenceSkill(local_model, labels=(" home", " store"), backend="mlx") as skill:
    receiver = TemporalReceiver(skill, scope="dispatch/v4", terms=terms)
    gate = receiver.fit(training, checks=development, verify=check_outcome)
    if not gate["retained"]:
        raise RuntimeError(gate)
    print(receiver.plan(["Pick up at the store just this once."]))
    digest = receiver.save("temporal.safetensors")
```

Use `backend="hf"` for PyTorch. See [the complete lesson](../examples/temporal76/lesson.py) and [runnable fit](../examples/temporal76/demo.py). `terms` maps exchangeable lower-case English phrases, such as `[("home", "store")]`. Verify this vocabulary for your domain. Duplicated messages or swapped counterparts across teaching and development are rejected. Both splits must cover all seven behaviors, each with 7–512 messages. The application callback `check_outcome(message, age, default, answer)` must return literal True for every outcome. Development selects settings and gates admission. It cannot estimate generalization.

## Responding to an event

Load a separately verified 7.4 skill with `skill.load(path, sha256=parent_hash)` and the fitted head with `receiver.load(path, sha256=head_hash)` on the same model, labels, backend, scope and exchange vocabulary. For applications prefer isolated branches.

```python
from origami import TemporalBranches

branches = TemporalBranches(receiver, authorize=permit, limit=128)
proposal = branches.propose(
    message, subject=account_id, order=sequence, event=event_id
)
decision = branches.resolve(
    proposal, order=sequence, current=still_current, render=default_questions
)
if decision["action"] == "verify":
    gate = branches.revise(
        proposal, order=sequence, current=still_current, verify=confirm_change,
        render=teaching_prompts, checks=validation_prompts,
        protected=other_accounts_and_controls, anchors=additional_prompts,
    )
    if gate["retained"]:
        digest = branches.save(new_path, subject=account_id, order=sequence)
```

These names represent **trusted application inputs**. [The isolated example](../examples/temporal76/isolated.py) demonstrates the complete offline flow. Keep one serialized worker per skill. Do not share mutable model hooks between concurrent requests.

- `permit(scope, subject, receipt)` checks the account, requested operation and approved version. Keep an authenticated registry outside the model. Use a monotonic logical order number for each account. A message, duration or proposal is never proof of authority.
- `still_current(proposal)` checks the latest event ID, subject, parent, message fingerprint and revocation state. The app owns ordering, replay rejection across restarts, scheduling and conflict handling. Retain an unresolved scheduled proposal and check it again at its effective order. At expiry, resolve against the current valid default. A superseded version must be re-evaluated.
- `confirm_change(proposal, order)` checks an independent source of truth, including the exact duration, destination and effective time. Reject stale or missing evidence. A simulated answer key powers the example. A production application could use an authenticated change of preference. If the record is already authoritative and sufficient, a table lookup is simpler.
- `resolve` proposes an override, reads a saved choice via two to four trusted phrasings, returns `verify`, asks for clarification or hands off. Keep uncertain cases pending. The default minimum logit gap of 5 is a heuristic. Never execute an override or use an expired default just because a prediction is confident.
- `revise` uses 2–64 teaching prompts, 1–64 separate confirmation prompts, 1–512 protected prompts and up to 512 additional anchors. Confirm that the trusted templates ask for the intended relationship. The same verifier is responsible for the target under each phrasing. A failed update leaves the branch unchanged. Escalate unsuccessful real changes instead of silently serving an obsolete preference.
- `branches.predict(subject, order=..., render=...)` is an inspection method. It scores the trusted prompts with the authorized version. Use `branches.load(path, subject=..., order=..., sha256=...)` on a fresh slot, with the **effective order of the version** and the current digest from the registry. `branches.rollback(subject, order=..., receipt=...)` returns to the pinned parent. To restore an intermediate version, retain its file and proof of approval. Revoke old exports in the registry. Keep all artifacts private.
- Bare `receiver.revise` changes the shared preference adapter in memory if checks pass. It is meant for controlled comparison. Preserve the previous file and digest before calling it. `skill.rollback()` detaches the entire preference skill. It does not select an earlier trained version.

## What the geometry does

The readout uses normalized pooled embeddings, middle and final hidden states plus two last-token views from 7.5. Exchange the endpoints. The half-sum and absolute difference provide features for duration. The signed difference and signed neighborhoods predict the endpoint. Development can select endpoint-neutral word features and an auxiliary score for the predicted replacement pattern. The six responses are supervision from the application. The system learns which profile to select. The available timing patterns and their transitions are supplied by the developer.

For a verified target, let the frozen answer direction be the normalized difference of the two output rows scaled by the final RMSNorm weights. The old rank-one skill adds this direction times the scalar product of its vector with the final MLP input. Fit a **delta** against the residual including that existing contribution. The solver removes from the training features the span of measured protected MLP inputs, then solves dual ridge with regularization 0.002 and desired margin 10. This constrains changes on measured rows in exact arithmetic. Precision, post-normalization and new inputs require empirical checks.

Reject a vector above 25% of the base projection norm, any change in a protected binary answer or unrestricted top token, or any update without a strict gain, all validation answers correct and a minimum absolute gap of 1. This is finite testing. The [unseen prompts](EVOLVE76_RESULTS.md) exposed losses despite passing those checks. Isolation keeps a separate numeric vector per admitted account and routes by trusted identity. The vector is learned, the isolation boundary is engineered. Neither step guarantees correctness on a changed account.
