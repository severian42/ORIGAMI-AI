# Evolve 7.5 · Relational Applicability Learning

[Run the shipping example](../examples/applicability75/README.md) · [Read the evidence](EVOLVE75_RESULTS.md) · [Load a preference](EVOLVE74.md)

A person usually chooses home delivery. “As usual” and “send it home today” both lead to home. The difference becomes visible when we change the *saved preference* while keeping the message fixed.

| Two verified outcomes | Meaning | Next step |
|---|---|---|
| Home if home, store if store | Apply | Read the saved preference |
| Store if home, home if store | Reverse | Read and invert a binary choice |
| Home in both cases | Override | Use home for this request |
| Store in both cases | Override | Use store for this request |
| Need more evidence in both cases | Investigate | Ask at most once, or defer |
| Outside the task in both cases | Preserve | Hand back to the original app |

The application owns identity, scope, permissions, the interpretation of the two choices and the source of verified examples. **There is no operation flag in the inference request.** This is an experimental two-choice controller. It does not recognize arbitrary new tasks or authorize actions.

## Use it

Open an [EvidenceSkill](EVOLVE74.md). The prior is optional for planning. Load a trusted skill when you want actual recall.

~~~python
from origami import ApplicabilityRouter, EvidenceSkill

labels = (" home", " store")
with EvidenceSkill(model_path, backend="mlx", labels=labels) as skill:
    skill.load(preference_path, sha256=preference_digest)
    router = ApplicabilityRouter(
        skill, scope="dispatch/v4",
        terms=[("home", "store"), ("house", "shop")],
    )
    report = router.fit(
        teaching_pairs, checks=development_pairs, verify=verify_response, tune=True,
    )
    if report["retained"]:
        print(router.plan(["Send it to the store today."]))
        digest = router.save("routing.safetensors")
~~~

Use `backend="hf"` for PyTorch. The [complete course](../examples/applicability75/lesson.py) supplies the two mappings used in the demo. Keys are messages and values are ordered tuples. Each tuple describes the two outcomes in label order. Examples include `(" home", " store")`, `(" home", " home")`, `("investigate", "investigate")` and `("preserve", "preserve")`. The latter strings are reserved. An implicit or indirect choice that does not contain either endpoint phrase has no directional signal in this version.

- `verify(message, hypothetical_default, expected_response)` must independently return literal `True` for each side. Use an authoritative scenario evaluator or independently adjudicated labels. A single successful interaction cannot establish both outcomes. The example uses authored supervision.
- Supply 5–512 teaching messages and 5–512 development messages covering all five actions. Exclude duplicates, counterpart exchanges and token-identical prompts. Phrase pairs must be unambiguous lowercase English words or phrases, 1–32 pairs. The exchange must undo itself on every input. Invalid messages, nonreversible matches and overlong prompts raise. Limit 2,048 characters and the model's token cap.
- `fit` requires at least 60% exact profiles, at most 20% incorrect substantive commitments out of all development messages, and predictions covering all five actions by default. Set `min_accuracy` and `max_false_answers` explicitly to tighten. Insufficient validation leaves the prior router intact. These checks do not establish release safety.
- `tune=True` selects among 80 settings on this development set. It rewards a correct profile by one and penalizes a wrong apply, reverse or override by three. Ties favor more correct responses, then fewer wrong commitments, then the first setting. The score is a design choice. Keep evaluation outside this process. With tuning off, `ridge`, `margin` and `signal` are fixed.
- `plan` needs only the messages. It returns a proposed operation, the action after confidence checks, a possible explicit target, the selected profile, the action margin and signed direction score. Neither score is a probability. A weak score or a directional tie yields an investigation.

### Resolve one request

Inside an open skill session, fit a router or call `router.load(path, sha256=trusted_digest)` on a matching instance.

~~~python
def permit(scope, subject, receipt):
    return (
        scope == service.current_scope
        and service.can_read(subject)
        and service.approves_preference_version(subject, receipt)
    )

result = router.decide(
    message,
    subject=customer_id,
    scope=service.current_scope,
    authorize=permit,
    render=two_preference_questions,
    ask=current_order.lookup,
    verify=current_order.confirm,
)
~~~

Use trusted metadata to grant access. Never delegate permissions to the message or the model. For a missing preference the receipt is `None`. A denied request returns `preserve` before measurement. The caller should route that action to its regular handling policy. No text is executed and the router cannot place an order.

For apply or reverse, `render(subject)` supplies two to four reviewed questions about the **stored** choice. They must yield the same label and each absolute two-token logit gap must reach `minimum`, default 5. Missing or unstable recall asks for evidence. Explicit overrides skip the saved skill. The underlying default stays unchanged.

For investigation, either omit both callbacks to defer, or supply both. `ask(ticket)` gets an immutable `InquiryRequest` containing scope, subject, message, reason and alternatives. It may return a label or `None`. Only literal `True` from `verify(ticket, proposed_label)` admits a one-time resolution. The action remains `investigate` and the trace records the call. A null answer means the application still needs help. Use a fresh authority for a changed order. Do not verify an answer against itself. Validate access to any records inside the callback too.

`rollback()` on the router restores one prior controller or clears it. The 7.4 preference adapter has its own rollback. Files contain numeric readout tensors, thresholds and a binding digest. Store the trusted file hash outside the file. A binding matches the base, backend, labels, scope and ordered phrase mapping. A preference can change independently of this controller, so the application must separately approve the current preference receipt. The interfaces are single-session. Do not share a live model concurrently.

## What actually learns

For request `q`, exchange the task's endpoint phrases to form `Tq`. Capture the original model's embedding, middle and final normalized states with all Evolve branches disabled. Use unit-normalized token averages at the three depths and final-position vectors at the latter two. Center and scale each block using the teaching views only. Let the resulting vectors be `a` and `b`.

~~~text
common = (a + b) / 2
difference = (a - b) / 2

action features = [common, 0.45 × abs(difference), 1]
choice features = [difference, 2 × signed local context]
~~~

A five-output ridge readout uses the action features. A separate signed ridge readout trains on explicit overrides alone. Local context counts neighboring words and short sequences up to five positions from each endpoint, using opposite signs for opposite mentions. It is a conventional hashed feature map. Each fit uses the dual solution `W = Xᵀ(XXᵀ + λI)⁻¹Y`. The action features stay fixed on exchange and the choice features negate for reversible, consistently tokenized phrases. At finite precision check both directions. Agreement under exchange alone cannot tell you whether either prediction is correct.

**The learned applicability component is a small external readout of real internal states.** No transformer weights are retrained by the router. The optional preference read still uses 7.4's real rank-one final MLP update. The router does not read that update to infer intent. Its job is to decide whether to activate it. It can make mistakes even when the default itself is known perfectly.

The [follow-up experiment](EVOLVE75_RESULTS.md) shows how to collect independently labeled counterexamples, refit while retaining the original lessons and test the candidate on new requests. A verified clarification by itself never triggers training or permanently changes a preference.
