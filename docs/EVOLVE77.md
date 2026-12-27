# Evolve 7.7 · Relational Memory Lifecycle

A temporary instruction can hide a permanent update. If the temporary instruction expires, the correct answer can be a preference that has **never yet been visible**. Keeping just the latest answer loses that distinction.

[Try it locally](../examples/lifecycle77/README.md) · [Study and errors](EVOLVE77_RESULTS.md) · [Python source](../src/origami/evolve/lifecycle77.py)

## What learns, and what the application supplies

| Component | Responsibility |
|---|---|
| `LifecycleReceiver` | Supervised readout of a frozen local decoder. Predict a `LifecycleIntent` from the current text. |
| `MemoryLifecycle` | Bind that intent to a verified subject, order, authority and exact prior version. Resolve lifetimes, conflicts and withdrawals with a declared policy. |
| `LifecycleReview` | Check even apparent no-ops. Hold further responses if a message is unresolved or verification fails. |
| `LifecycleSkills` | Train and reactivate isolated rank-one preference versions. A competing instruction never becomes training evidence on its own. |

A `MemoryDecision` is an application decision. A stored destination can be sufficient if you simply need a deterministic answer. To evaluate actual learning, separately inspect `LifecycleSkills.predict` with its native reads. It does not substitute the target label for a permanent native answer.

## Example integration

Use [the complete lesson](../examples/lifecycle77/lesson.py) for the supplied synthetic vocabulary. The following integration sketch assumes a private authenticated service that supplies the callbacks. The verifier must know the intended change independently of the proposal.

```python
from origami import EvidenceSkill, LifecycleReceiver, MemoryLifecycle, LifecycleReview

with EvidenceSkill(model_path, labels=(" home", " store"), backend="mlx") as skill:
    receiver = LifecycleReceiver(skill, scope="dispatch/v4", terms=terms)
    receiver.load(head_file, sha256=trusted_head_digest)
    history = MemoryLifecycle(
        scope=receiver.scope, subject=account_id, labels=receiver.labels,
        authorize=can_read_history,
    )
    review = LifecycleReview(history)
    change = history.propose(
        receiver, raw_message, event=request_id,
        order=trusted_order_number, priority=authority_rank,
    )
    print(history.preview(change))
    decision = review.submit(change, verify=confirm_instruction)
    if review.pending is not None:
        enqueue_review(review.pending)
    print(decision.action, decision.answer, decision.sources)
```

Use `backend="hf"` for the PyTorch path. Without a readout use `history.draft(intent, event=..., order=..., priority=..., message=...)` for trusted structured inputs. No action is executed. The application's permissions, conflict policy and ledger are part of the result.

### Policy contract

- One instance per subject and relationship. Authenticate the scope, subject, sequence, event ID and priority before passing anything to the model. `authorize(scope, subject)` must return literal True. No multi-user routing is inferred from text.
- Orders are nonnegative integers. Multiple messages may arrive within an order. An exception applies for one or two orders beginning now. The stop boundary is excluded. A standing change starts now or next order. Submit events in order. A future preview assumes no incoming messages. Reads never advance a persistent clock.
- The higher trusted priority wins, within 0–255. At equal priority a live exception takes precedence over a standing change. Contradictory live exceptions of equal priority require investigation. For standing rules the most recent effective time wins. A tie with different answers also requires investigation. Agreeing sources remain individually addressable.
- Withdrawal references the earliest or latest still-live exception in admission order, or the latest standing instruction including one scheduled for the future. A missing reference or insufficient authority requires investigation. A less privileged cancellation cannot silently remove the next eligible rule. The old record remains in the log. Time never rewrites a completed transaction.
- `preview` compares decisions with and without a proposed event at all remaining start and expiry boundaries. `resolve(order, standing=True)` inspects the default layer beneath a temporary exception. `resolve` can report override, standing, investigate or recall. Recall requires the original approved skill or another trusted default.
- The low-level `admit` checks only mutations. A refusal leaves the original history intact. Calling the bare resolver after a refusal can expose a stale answer. Prefer a single `LifecycleReview` per serialized stream. `submit` checks all non-ambiguous changes, including apparent no-ops. An unresolved submission suspends further decisions through the wrapper. A trusted reviewer may draft a corrected intent bound to the same event, message, order, authority and parent, then submit it for verification. An admitted conflict can be resolved by another verified event or expiry.
- A verifier should check the authenticated context, message fingerprint, operation, destination, timing, exact reference and parent. An answer from the model is never sufficient. If no independent source can verify the action, keep it pending. Do not give the model credentials or arbitrary execution rights.
- `history.save(path)` returns a file digest. Restore into an empty matching instance with `history.load(path, sha256=..., version=...)`. Maintain the trusted live version, hashes, monotonic watermark, revocations, pending queue and already handled request IDs in the application. Only admitted mutations are in the log. The review wrapper is in-memory. After a restart replay unresolved messages before serving. Missing verification state should block serving.
- Use one serialized worker per skill. Default budget is 256 history entries, at most 1,024. Budget exhaustion raises. No automatic compaction, credential storage, arbitrary calendar parsing, multi-party identity resolution or concurrency control is included.

## Teaching and reversing a real numeric skill

Start with an approved [7.4 preference skill](EVOLVE74.md) loaded into the same open `EvidenceSkill`. Use one `LifecycleSkills(history, receiver, authorize=permit_version)` per history. Authorize the scope, account and version receipt independently. Check the review queue before training or reading any skill. Never call the bare skill to bypass an open review.

1. When a standing rule is effective and unambiguous, call `learn(order=..., verify=..., render=..., checks=..., protected=..., anchors=...)`. The second verifier checks the specific event and effective order. A delayed update cannot train early. A temporary override remains separate.
2. The previous eligible retained vector is the starting point. Training uses the [7.6 projected delta and protection gates](EVOLVE76.md). A successful edit keeps its own numeric version. A failed edit cannot substitute the obsolete answer for the new rule. Budget is 32 versions by default, at most 256.
3. Save each retained version using `save(path, event=id)`. Restore approved versions with `load(path, event=id, sha256=trusted_digest)` after loading the history and parent. The receipt binds the version to a particular event and parent model. Keep the previous files. A later withdrawal can select an earlier branch without training again.
4. `predict(order=..., render=...)` returns a live override, a request for investigation or the authorized numeric reads. A missing required numeric version triggers investigation. Raw reads are diagnostics. Check agreement, margins and independent outcomes before use. Only call this operation for the trained task, with trusted prompt renderers. Route unrelated requests separately, even when the account is identical.

See [the sequential experiment](../examples/lifecycle77/retention.py) for actual reloads. It uses synthetic verification and tests two successive weight updates per subject. The experiment and policy do not establish reliability on unrestricted chat.

## Why measure consequences?

A readout sees the current text twice, once with the two choice vocabularies exchanged. It separates choice-neutral features from signed direction features. One supervised ridge head estimates ten operations. Another estimates the choice for operations that name one. Candidate operations are also described by their effects on four artificial histories at three order numbers. These probes include two opposing exceptions in both orientations. A withdrawal that appears identical on an empty history can have a different signature on a contested one.

Development may add a penalty for disagreement between the predicted response profile and each candidate profile. It can also turn that term off. Scope and clock rules are engineered. The training signal comes from labeled operations. The experiment measures whether the additional geometry helps beyond an ordinary classifier with the same measurements.
