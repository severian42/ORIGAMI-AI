# Evolve 11.2 · Active Interference Discovery

Already have two or more expressions of the same transaction? See [grouped review and cross-wording qualification](INVARIANT113.md).

**You can afford eight checks. Which eight should you buy?** Suppose your assistant learned to route shipping requests. A shared correction may help some questions while overriding answers the original model got right. NEXUS compares what the frozen and updated receivers would say, then asks your application to resolve disagreements that could change *other* decisions.

[Evidence and limits](ACTIVE112_RESULTS.md) · [Run a controlled example](../examples/active112/demo.py) · [Replay both studies](../examples/active112/README.md)

## Quick start

Use the matching source archive in a new environment and run the example. Python 3.12 was used for the study.

~~~bash
python -m pip install origami-local==11.6.0
python examples/active112/demo.py
python examples/active112/recount.py
~~~

The example uses three simulated sensors. A correction that fixes a primary sensor overrules two sensors wired in reverse. Calibration handles the first reversed sensor. The controller selects one measurement of the second and extracts a reusable correction that also works with the opposite answer on another input. The verifier performs integer comparison. This positive control tests the plumbing with known structure.

## Add discovery to an application

Begin with a [private NEXUS learning session](NEXUS11.md) and a successful [isolation pass](ISOLATION111.md). Budget for the review pool and the entire qualification panel at session creation. The standard Budget allows eight discovery requests. This is separate from the practice review budget used by the original training rounds.

~~~python
from origami.nexus import Budget
from origami.api import Nexus

def review(prompt):
    # Look up a checked application outcome. No record means no verdict.
    return confirmed_outcomes.get(prompt)  # "yes", "no" or None

with Nexus.local(
    local_checkpoint, verify=verify, version="inventory-v1",
    budget=Budget(reads=1024, discovery_reviews=8),
) as model:
    model.learn(protection_pairs)
    for lesson in verified_lessons:
        model.learn(lesson)
    if model.isolate(calibration_pairs)["decision"] != "isolate":
        raise RuntimeError("No eligible isolated receiver")

    log = model.discover(unlabeled_requests, review=review, limit=8)
    for step in log["trace"]:
        print(step["index"], step["action"], step["other_switches"])

    if log["decision"] == "discover":
        result = model.qualify(independent_tests)
        if result["passed"]:
            pin = model.save("verified-receiver.json", serving=True)
        else:
            print(result["reasons"])
            model.undo()
~~~

The variables above belong to the application. Supply a local model, a deterministic **verify(prompt, answer)** that returns a Python boolean, separate lists of opposing pairs for protection, lessons, calibration and qualification, and fresh strings for discovery. The review callback may fetch a trusted transaction outcome, query a simulator or ask an authorized reviewer. The session calls the verifier on both the reported answer and its opposite. If these calls all consult the same record, they check consistency and do not create multiple independent facts. Do not send sensitive prompts to third parties by default.

### What the controller can and cannot see

- Give it a list of unlabelled strings. No answer key, group IDs, domain names or partner links are required by the selector. Each string gets one frozen observation. Only strict disagreements are candidates. A tie does not justify spending a check when one end can only abstain.
- A request for a verdict consumes a review even if the reviewer returns None. Invalid or contradictory answers stop the operation. Discovery consumes at most 512 strings and 32 reviews, further limited by the session budget, a 500,000-character pool cap and 4,194,304 representation entries. These are per-call limits. Maintain an application-level cost ledger across sessions and retries.
- The receipt contains zero-based indices into the original pool. **other_switches** counts other unreviewed decisions predicted to land on opposite sides under the two possible verdicts. **moved_others** counts actual changes of side from the current position. Neither counts verified improvements. A projection with no remaining independent direction can stop early.
- All pool prompts, including unselected ones, are excluded from qualification. Split related incidents upstream to prevent paraphrase leakage. The API checks normalized text. A successful pass is terminal until undo. An abstention keeps the current receiver. Use a single worker and do not mutate a session from inside a callback.
- Run qualification with fresh, balanced pairs from *all* affected domains, including new tasks. The controller does not know the task list of an unlabeled pool. The application must supply that coverage. Existing gates still apply. The new gate also vetoes losing any previously correct isolated response or failing to gain at least one complete pair over the isolated parent. This stricter gate can reject an average improvement.
- **decide** and **explain** still each need one frozen read, one existing decision vector and one affine strength rule. Neither calls the verifier. A private journal contains the pool and queried outcomes. Its replay recomputes the selected indices and rechecks the verdicts without buying new reviews. Save the digest separately. Only a passed serving export omits examples and needs no session history. Undo after a failed trial and keep the last approved receiver separately.

## What changes mathematically?

For unit hidden state x, base margin b and learned shift d, the answer depends on the sign of b + αd. A strict disagreement has a switch at t = −b/d inside (0,1). The current controller has raw strength hᵀθ for h = (1,x), clipped to [0,1] when applied. For strict switches, clipping does not change which side of t the strength lies on.

Build a matrix A with rows for earlier frozen/full disagreements and one-sided ties. For a review candidate i, remove its projection onto the span of A and previously reviewed rows. Call the remaining vector zᵢ. Let the independent verdict choose the target uᵢ = tᵢ + 0.45 to apply or tᵢ − 0.45 to preserve. The update is

~~~text
Δθ = (uᵢ − hᵢᵀθ) zᵢ / ‖zᵢ‖²
~~~

Every protected row has zero dot product with this step. The selected row reaches its requested target because hᵢᵀzᵢ = ‖zᵢ‖². Among steps in the remaining subspace this has minimum Euclidean norm, by Cauchy–Schwarz. Earlier decisions where both endpoints agreed remain on that side throughout interpolation. These statements hold in exact arithmetic. The implementation checks residual size, drift and actual answer losses. It can abstain rather than claim protection for a failed numerical solve.

**How does it choose a question?** For each possible review, compute the effect of both hypothetical outcomes on the other available switch margins. A clipped linear ramp gives a soft decision near each crossover. Score the summed squared difference between these responses, plus a small variance reduction term. Choose the largest score, observe one verdict, then remove that direction before asking again. This forecasts which decisions could change. It does not predict the truth of the verdict. See the [method lock](../examples/active112/METHODS.md).

The protection result is finite. New phrasings can move in directions outside the observed span. The method operates on a binary readout of frozen hidden states. It does not train the decoder or establish general retention.

## Could those reviews have changed this answer?

After discovery, run **model.explain(prompt)** on the private session. Inspect **review_range**. It returns the minimum and maximum strength and signed margin, the number of verified reviews and **answer_can_change**. Each review can have one of two verdicts. Keep the eight review identities fixed, even if another verdict would have led the active search down a different path.

The final affine coefficients are linear in these hypothetical verdict changes. When a new constraint is added, the engine first removes from every previous change the component that would move the new constraint. It then adds the new change as another column. For a new question, summing the negative contributions gives the minimum and summing the positive contributions gives the maximum. Clip both ends and check whether the answer can change. This requires one dot product per review without enumerating verdict combinations. A tie is distinct from a yes or no answer.

A narrow range means the selected evidence has little leverage here. A wide range says nothing about which answer is true. Changing the selected prompts, decoder, controller, or strength targets changes this range. This diagnostic was added after the main study and does not influence actions. Serving exports intentionally omit the review directions.
