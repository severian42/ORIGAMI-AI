# Evolve 7.3 · Autonomous Concept Resolution

[Run the two-account demo](../examples/resolution73/README.md) · [Evidence and failure modes](EVOLVE73_RESULTS.md) · [Earlier concept grounding](EVOLVE72.md)

**Which fact would change the decision?** A customer asks for the usual delivery method. Two accounts send the same message. One expects home delivery, the other expects pickup. No amount of repeating that sentence will tell them apart. A prior pickup record might.

The resolver constructs a binary question using a past situation whose consequences are known. The developer connects a local archive, simulator or reviewer. The model never executes generated text. The source gets a structured probe with the subject, a reference and an outcome description. It does not receive the live pair, its predicted answer, or a label to confirm. Your source still sees individual texts. Treat them as private.

## A small contract

Use a frozen [LatentComposer](EVOLVE70.md), its three fitted skill maps and a separately affine [RelationalOperator](EVOLVE71.md). Run `composer.calibrate()` to locate attention sites. Keep all four objects in the same composer session.

~~~python
from origami import ConceptResolver

resolver = ConceptResolver(operator, scope="customer-17/shipping-policy-v3")
summary = resolver.fit(
    requests, events, decisions, verified_triples,
    controls=([reference_request], [reference_event]),
    equivalent=same_role_meaning,
    verify=valid_teaching_response,
)

case = (message, shipment, outcome_descriptions)
diagnosis = resolver.diagnose(*case)
ticket = resolver.plan(*case, budget=1)
if ticket:
    print(ticket["alternatives"])
    print(ticket["probe"].question)
    print(ticket["if_yes"], ticket["if_no"])

result = resolver.resolve(
    *case,
    observe=archive.lookup,
    verify=independent_decision_check,
    confirm_fact=independent_archive_check,
    budget=1,
)
print(result["original"], result["proposal"], result["answer"])
print(result["spent"], result["stored"], result["reused"])
~~~

The [executable example](../examples/resolution73/demo.py) provides all fixtures and callbacks for MLX and PyTorch.

- `requests`, `events` and `decisions` group approved descriptions by meaning, as in 7.2. Each group has at least two descriptions. The teaching verifier checks complete triples. Membership is explicit supervision. Up to 512 texts per role, 64 groups per role and 4,096 triples.
- Reserve one to eight **control groups** per input side by naming a text from each. At least two live groups must remain per side. Control texts never serve as live items. Include a verified response against each live group for a useful control. A consequence question must have both a positive and a negative group. The planner never fills in missing teacher labels to define a question. Insufficient coverage can leave a role unobservable. A learned response table must support all live pairs.
- `outcome_descriptions` maps 2–8 distinct single-token names to descriptions. The descriptions can span multiple tokens. Keep all texts distinct. Use only the fitted task and vocabulary. A novel concept outside the supplied groups can be incorrectly projected onto an existing one.
- `observe(probe)` returns literal `True`, `False` or `None`. An unavailable check consumes its fee and stops the current search. The response is about the control case. Do not expose a live target lookup. No other model or network service is required.
- `verify(left, right, descriptions, proposed_key)` must independently confirm a proposal. Without that authority the library returns the original decision and exposes the proposal for review. No hidden use of evaluation labels occurs in the planner. In deployment the check costs real work. A verifier that can compute every answer cheaply may already be the better solution.
- `confirm_fact(probe, reply)` must also return literal `True` before retention. Agreeing with a final answer does not certify every step. Use a separate trusted source when the observer might be wrong. No approval means no new memory.

## How it chooses

`diagnose` returns the three leading exemplars per input and per candidate description, their relative weights, remaining mass, top-two margin and the number of checks separating those two interpretations. `plan` returns a single ticket or `None`. The ticket shows the leading interpretation on each side of a split. These can differ from the globally leading pair.

From three frozen feature depths and learned skill coordinates, form weights `p` and `q` over the live input groups and `v_k` over the meaning of each outcome description. Write `T_ijc` for the response table derived from verified triples with neighborhood completion. The match score for answer `k` is

~~~text
u(k) = Σᵢⱼ꜀ pᵢ qⱼ Tᵢⱼ꜀ vₖ꜀
~~~

For a question about one slot, split its hypotheses into positive and negative sets according to **directly observed** reference responses. Let `u_yes` and `u_no` be branch scores weighted by their estimated masses. For a test on one candidate description, other candidates keep their original scores scaled by that branch's mass.

~~~text
value = max(u_yes) + max(u_no) − max(u)
priority = value / observation_cost
~~~

The code evaluates every available partition, removes equivalent cuts, skips tiny branches and ignores gains below the minimum. Among equal priorities it favors lower cost and a more balanced split. The score is an exact one-step comparison for that product-belief utility, conditional on the weights and the table. It does not predict a calibrated probability of a correct native answer. It provides no global optimality guarantee for a sequence of questions. An identically distributed pair that produces different answers can be separated by a single reliable binary distinction when the reference separates it. If all available facts agree, the ambiguity can remain.

After each reply the engine filters only the affected slot and renormalizes. It combines the corrected prototypes, uses the frozen operator to synthesize a continuous output vector, and temporarily writes query and outcome keys at calibrated attention sites. Original and proposed decisions use the model's native vocabulary readout. A change requires agreement with direct geometry and table completion, evidence, and independent verification. Edits live in the receiver. The original model and operator weights stay fixed.

## Spend the budget deliberately

~~~python
# Obtain the ten highest-value one-question tickets before calling a source.
tickets = resolver.prioritize(cases, limit=10)
for ticket in tickets:
    index = ticket["case"]
    print(index, ticket["expected_gain"], ticket["probe"].question)
~~~

Each case is a tuple of two inputs and a description dictionary. A queue contains up to 512 cases. Ranking never calls a source. Execute selected cases with `resolve`. It recomputes priorities against current memory. If data or memory changes, a ticket can change. Queue scoring reads model features and is not free. `costs=(1, 2, 1)` prices left, right and outcome questions separately. `budget` is an integer from 0 to 4. `min_gain` is a utility floor in [0,1]. Zero budget can still use previously verified facts. `protect=True` bypasses the entire review and calls the original operator.

## Retain a fact, never an answer

Each observation is scoped to a role, exact input text, reference question, task binding and developer-provided scope. A customer name, account partition or time version absent from the message needs its own scope. Never reuse a scope when the underlying state changes. Repeating a text with a different partner can reuse the fact while reversing the final answer. New wording requires new evidence. This is bounded memory with a 512-fact limit, not weight training or general memory of an individual.

~~~python
resolver.save("private-facts.json")  # new local file, includes source text
resolver.clear()
resolver.load("private-facts.json", confirm_fact=independent_archive_check)
~~~

Loading requires empty memory, matching bindings, consistent facts and independent revalidation. The checksum detects accidental edits. It does not authenticate the source. Refit or clear to invalidate retained facts. Keep ledgers private. The observer and verifiers are trusted application callbacks and exceptions propagate. Avoid changing the resolver from callbacks.
