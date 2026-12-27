# Evolve 7.8 · Autonomous Relational Scope Discovery

**What should the model consult?** A customer can have several preferences with the same two possible values. Getting the value right by reading the wrong preference will break as soon as one changes. This alpha learns to choose among a registry of known skills. It adds no automatic writes.

[Run on MLX or PyTorch](../examples/scope78/README.md) · [Read the full study](EVOLVE78_RESULTS.md) · [Implementation](../src/origami/evolve/scope78.py)

## Start from the answer that would change

Hold the question and account fixed. Evaluate the response under assignments that differ in one preference. Mark that relation as necessary if any such flip changes the verified response. A single observation can hide a dependency. Two preferences can have the same value today.

```python
from origami import discover_scope, scope_worlds

names = ("delivery", "repair", "lesson")
table = {w: w[0] == w[1] for w in scope_worlds(names)}
decision = discover_scope(names, table)
assert decision.action == "compare"
assert decision.relations == ("delivery", "repair")
```

For binary outcomes on a complete cube, this support is exact. Any omitted coordinate can be flipped without changing the response. Following a path of those flips connects any assignments that agree on the support. Each included coordinate has a witness pair that requires it. This argument describes the **supplied table**. Predicting the table's operation on unseen prose is a separate statistical problem.

Use two to six distinct ordered relation IDs. One world is a tuple of Booleans. True represents the first of two native label tokens. There are 4 to 64 worlds per question. A direct projection selects one relation, pair equality requests a comparison, an invariant table leaves the ordinary receiver in charge, and any missing, unknown or unsupported pattern defers. This includes negations and three-way dependencies. Invalid data raises an error. A full profile of `None` represents an underspecified request.

## Train a receiver

```python
from origami import EvidenceSkill, ScopeRouter

def train(model_path, backend, examples, development, validate, destination):
    with EvidenceSkill(model_path, backend=backend, labels=(" home", " store")) as model:
        router = ScopeRouter(model, relations=("delivery", "repair", "lesson"))
        gate = router.fit(examples, checks=development, verify=validate)
        if not gate["retained"]:
            return gate, None
        return gate, router.save(destination)
```

Each split maps question text to a complete table. Use a trusted checker `validate(question, world, outcome) -> True`. Only literal approval passes. A verifier that just repeats a model prediction cannot establish correctness. The [example](../examples/scope78/lesson.py) encodes known dependencies and fabricates response tables to test the pipeline. Supply independent evidence for real deployments. Avoid impossible combinations and ambiguous labels. If you cannot intervene or verify a world, leave its response unknown.

Each split must cover preserve, investigate, all singles and all distinct pairs. The limit is 512 questions per split, 2,048 characters per input and the receiver's token limit. The fitter rejects overlapping normalized text and token sequences. Development data selects views, penalties, auxiliary scores and margins. The gate requires coverage of every decision, at least 70% exact and at most 15% wrong active requests. A failed refit keeps the earlier head. These are development checks. Keep a final independent panel.

The router pools normalized hidden states at embedding, middle and final depth plus middle and final last-token states. With hidden width d, each native view has 5d features. A second clause view and hashed lexical features are optional. The dual ridge fit predicts the operation class and the incidence of individual relations and actions. At inference the score for a class is its direct prediction minus half a selected weight times the squared distance to its action and membership code. A narrow lead triggers investigation. The selected weight can be zero. Saved numeric heads are tied to the ordered registry and the receiver binding. They contain learned parameters and must be treated as private.

## Serve only approved reads

```python
from origami import EvidenceSkill, ScopeRouter, ScopeBank

def answer(path, backend, snapshot, digest, registry, authorize, subject, text):
    with EvidenceSkill(path, backend=backend, labels=(" home", " store")) as model:
        router = ScopeRouter(model, relations=("delivery", "repair", "lesson"))
        router.load(snapshot, sha256=digest)
        bank = ScopeBank(router, authorize=authorize)
        for name, file, trusted_digest, render in registry:
            bank.attach(name, file, sha256=trusted_digest, render=render)
        return bank.answer(text, subject=subject, guarded=True)
```

In a long-running service reuse a serialized worker with an open model and a pinned registry. For planning only, use `router.plan([text])` before loading any values. A plan has no permission to read. Do not share the model across concurrent requests or permit policy callbacks to mutate it.

1. Authenticate and bind the subject outside the model. Only use prompts about that subject. This API does not resolve people mentioned in arbitrary chat. Bind each relation, file, digest, receipt and renderer in a trusted manifest. A digest inside an untrusted folder does not establish provenance.
2. Require `authorize(subject, None, None)` for the request and `authorize(subject, relation, receipt)` for every requested skill. Check entitlement independently of predictions. Denial raises `PermissionError`. Never use a model to infer permission. Supply two to four distinct trusted native probes from `render(subject)`. Never copy arbitrary request text into them.
3. With `guarded=True`, weak proposals below 0.20 or inconsistent final clauses defer before any value read. This syntactic challenge can discard needed context. It can veto a proposed activation and cannot authorize a different one. The default is off. The follow-up used the additional contrasting lesson too.
4. For 7.7, call `bank.attach_history(name, history, review=review, render=render)` with matching `LifecycleSkills`, `LifecycleReview`, same subject, scope and loaded parent. Pass a trusted `order` to `answer`. Authorize the pinned history version and parent independently. Keep the review queue persistent and rebind after changes. A pending correction, stale binding, conflict or unavailable branch cannot silently return an older answer. A valid temporary override may return directly. Keep other durable versions isolated.
5. Numeric reads apply each existing rank-one update separately, then restore the original computation. The bank requires agreement and an absolute two-token logit gap of at least `minimum` (default 1.0), and rejects ties. Recheck permission before returning. Pair equality is evaluated by Python on two checked values. These are restricted decisions. The base weights on disk do not learn a general comparison algorithm.

| Result action | Application responsibility |
|---|---|
| `preserve` | Run the original, unmodified model if appropriate. No base completion is generated here. |
| `investigate` | Resolve ambiguity, refresh authorization or request confirmation. No answer is supplied. |
| `activate` | Inspect one token value and verify scope before use. |
| `compare` | Inspect a Boolean equality result. Distinguish `False` from `None`. |

The result also includes the proposal, reason and diagnostics. Raw reads can expose individual values even on a comparison. Only grant access if the caller may see both. Redact diagnostics from user-facing responses. Agreement is evidence about read stability, never proof of truth. Keep explicit application routing where it already exists. Use review mode for uncertain or consequential decisions.
