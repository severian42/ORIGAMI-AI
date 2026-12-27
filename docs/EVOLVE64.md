# Evolve 6.4 · Relational Boundary Discovery

A dispatch policy changed. Does every express return need a second review? Just express returns at a walk-in desk? Or did someone rewrite the form while keeping the policy the same?

`BoundaryDiscovery` compares **decisions on the same situation** under two policies. It picks a limited set of comparisons to send to your checker, proposes a condition for reversing the old decision and tests the result before activation. You can ask which revisions changed an answer and read an earlier version.

[Run the example](../examples/boundary64/README.md) · [What worked and what broke](EVOLVE64_RESULTS.md)

## When to use it

Use this Python preview for a two-way decision with repeated contexts, an independent old and new source of truth and a small budget for checking examples. The wording of each case may change. You supply the correspondence between versions. Include multiple manifestations of a request so that its context can vary independently of its identity.

- **Rule** means a reversal tends to hold across the nearby contexts of an affected request.
- **Exception** means a reversal holds in some of those contexts and disappears in others.
- **Wording** means the bounded search found evidence for unchanged decisions. The changed text itself need not be a paraphrase.
- **Uncertain** means competing scopes remain plausible or the neighbors give an intermediate result. Collect a counterexample before relying on a distinction.

These definitions depend on what varies. If every walk-in order is express, a walk-in exception and an express rule could agree on all your examples. Add an ordinary walk-in order or an express delivery. No number of repeated reviews of the original cases separates those two explanations.

For a first run use the [complete synthetic example](../examples/boundary64/tickets.py). For your own data, provide these four inputs.

| Input | What to supply |
| --- | --- |
| `source` | 1–256 pairs of different original requests. The first request in each pair must take label A and the second B. |
| `cases` | 8–128 pairs of **the same situation** before and after a change. These strings can be identical within a pair. |
| `checks` | 2–64 separate before/after pairs with both changed and protected cases where available. Include close misses. |
| `verify` and `review` | Independent functions backed by an authoritative table, trusted program or human review. Keep a further test set outside all calls. |

~~~python
from origami import BoundaryDiscovery

# original[text] holds "A" or "B".
# revisions[before, after] holds (label_before, label_after).
def verify(text, label):
    return original[text] == label

def review(before, after):
    return revisions[before, after]

with BoundaryDiscovery(model_path, backend="mlx", feature_order="mixed") as engine:
    engine.fit(source, verify=verify)
    prior = engine.version
    report = engine.update(cases, checks=checks, review=review,
                           budget=min(24, len(cases)))
    print(report["kind"], report["action"], report["reason"])
    print(report["gain"], report["false_changes"])
    print(engine.predict(new_requests, version=prior))
    print(engine.predict(new_requests, trace=True))
    engine.save("private-history.json")
~~~

For roles and other order-sensitive fields, start with `feature_order="mixed"`. It gives adjacent phrases space alongside single words under the same 32-term limit. The default `"short"` reproduces the primary comparison. Use the same choice at replay.

Use `backend="hf", device="cpu"` for PyTorch on CPU. Choose two distinct, single-token labels with `labels=("A", "B")`. The underlying [Dynamic Engram](EVOLVE62.md) requires a supported local decoder with a dense, bias-free output projection. The default weight limit is 4 GB. Requests have a 2,048-character and 256-token limit including the decision suffix for tokens. Predict in batches of at most 512. No labels, example records or network access are built into the engine.

**Every review consumes one version**, including a veto. The first version after fitting is 0. An update can return `commit`, `preserve` or `review`. Only a commit adds an active change. A review leaves the current answers in place and flags a need for investigation. The default budget is 16. The method spends exactly the requested number of case reviews and then checks every qualification pair. Failures before completion leave the stored history untouched. Any external work performed by the reviewer still costs you.

## What the engine learns

1. **Read the original request.** A paired kernel ridge reader uses mean and final hidden states from the frozen decoder, token and character features, and their interaction. Every version starts with this reader. The study measures supervised classification through that reader. Model weights, chat generation and LoRA stay unchanged.
2. **Find candidate scopes.** Keep up to 32 frequent words and adjacent word pairs that usually survive rewording. Try individual terms and two-term conjunctions with at least one eighth support, plus all and none. Adjacent terms capture order in phrases such as “east before west.” Rare, implicit or discontinuous conditions can escape this vocabulary.
3. **Buy informative comparisons.** Each review reveals whether the two verified labels differ. At a prospective case let p be the fraction of distinct surviving change sets predicting a reversal. Prefer high 4p(1−p), with small bonuses for diversity and for checking neighbors after a reversal. Eliminate inconsistent predictions. All probe texts are available up front. Only selected labels are requested.
4. **Recover the change.** Take a strict majority of the shortest exact clauses. When none fits, use ridge regression over reviewed examples. The report includes `probes`, their binary `effects`, the number of distinct feasible masks in `versions`, and a predicted `support` bit per discovery case. Multiple clauses can agree on every observed case and diverge later. A single surviving mask does not prove a unique explanation.
5. **Measure scope.** Average within-version similarities across both renderings. Use the three nearest other cases as estimated alternative contexts. Among predicted reversals, measure the fraction of these neighbors left unchanged. At most 0.16 suggests a rule. At least 0.32 suggests an exception. These are fixed heuristics. The learner receives no context IDs. Scrambling the neighborhoods is a separate diagnostic in the study.
6. **Try the proposed decision.** For a binary answer, reversing twice restores the original. Apply each approved reversal in order. Approve a new one only for a rule or exception with positive net correct-answer gain against the revised check labels and zero proposed flips on unchanged checks. A changed case may have matched the new policy by accident before the edit. `lost_vs_new` counts such regressions as well. A wording diagnosis with any observed change on the checks goes to review.
7. **Audit each release.** Test the exact same held-out requests at consecutive versions, then vary formatting and vocabulary independently. A correct change mask can flip a wrong initial answer into another wrong policy decision. An unchanged mask can leave the model sensitive to rewording. Count these failures separately.

The two scope labels help diagnose the proposed change. Both use the same reversible binary operation. An incorrect scope label can coexist with a correct answer. No loss on the check set is a local condition. It cannot guarantee preservation outside the examples supplied.

## Rollback and private replay

~~~python
with BoundaryDiscovery(model_path, backend="mlx", feature_order="mixed") as engine:
    engine.restore("private-history.json", verify=verify, review=review)
    print(engine.predict(new_requests, version=0))
    if engine.version:
        engine.rollback()
~~~

Keep historical verdicts available. Replay reopens the original model, repeats the review and checks the resulting decision records. A different reviewer response or numerical change can cause rejection. Save to a new private path each time. The log contains raw requests and review metadata. Its digest detects ordinary corruption and cannot authenticate an untrusted file. Only restore your own records. No automatic export or deployment. Rollback removes the latest review in memory. Up to eight reviews per session. Keep the underlying cases disjoint across all versions, even if you edit their spelling. Automatic checks cover normalized strings and token sequences. Split by real request or account yourself.

The engine is an opt-in companion to [Adaptive Consolidation](EVOLVE63.md). Use that path when you need a LoRA expert. This release isolates the question of which answers to change on a fixed reader.

## Show a developer the evidence

~~~python
detail = engine.explain()  # latest review, or supply version=1
print(detail["active"], detail["clauses"], detail["required_votes"])
for changed, neighbor, also_changed in detail["reviewed_neighbors"][:3]:
    print(cases[changed], cases[neighbor], also_changed)
~~~

Run this inside the session with the matching list of discovery cases. For a sparse change, each inner list is a conjunction of literal word or adjacent-word matches. An empty inner list always fires. The number of matching clauses must reach `required_votes`. A ridge fallback uses similarities and has no literal clause list. An inactive revision reports `preserve`. Compare `detail["decision"]` with the active method to distinguish a proposed change from one the receiver uses.

Each row in `reviewed_neighbors` links a verified reversal to a reviewed neighbor and reports whether that neighbor also reversed. These are zero-based indices. Similarity suggests a comparison but cannot establish that two cases are the same request. An empty list means that no such reviewed comparison exists. Clause text can reveal private information. Handle the output like the original requests.
