# Which test would change the decision?

A new reporting job has to match a legacy one. All your examples have exactly one payment per invoice. An inner join, a left join and a filter can produce identical reports. Ask what happens when one invoice has two payments. Then ask about an unpaid invoice. Those two observations can decide the rule.

Install `python -m pip install origami-local==11.6.0`. Get the example scripts from the [11.6.0 source archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip). Try `origami investigate demo` without loading weights. [Run the SQLite example](../examples/investigator.py) to see the caller supply independent replies for Evolve.

## Let a trusted checker answer

~~~python
from origami import Investigator

case = Investigator(
    {
        "inner":  {"two": [7, 7], "none": []},
        "outer":  {"two": [7, 7], "none": [7]},
        "filter": {"two": [7],    "none": []},
    },
    costs={"two": 2, "none": 1},
    budget=3,
    max_queries=2,
)
print(case.ask())
result = case.run({"two": [7, 7], "none": [7]}.__getitem__)
assert result.rule == "outer"
assert result.spent == 1  # The missing invoice alone settles this branch.
print(result.report())
~~~

Each row is one possible rule. Each column is an available question. Values are predictions. Replace the example callback with your own trusted, bounded, read-only implementation. Check known metadata first. If the rule is declared and trusted, just use it.

For manual investigation, call `q = case.ask()`. When it returns a question, inspect `case.probe(q.key)` and `case.predictions(q.key)`. Give the result to `case = case.observe(q.key, answer)`. Methods return a new branch. Reusing an older branch starts again from its prior budget. Cap costs across branches in your application. The library imposes no timeout on your callback. A failed automatic read consumes the attempted query and stops without retrying. A JSON null is a valid answer, so raise an exception if the reader is unavailable. Reports can contain sensitive inputs and answers.

| Status | Meaning |
|---|---|
| needs_evidence | The next question can separate surviving rules. |
| identified | One supplied rule fits. Verify it on independent examples. |
| ambiguous | The available questions cannot separate the survivors. Extend the evidence. |
| budget_exhausted | Informative questions exist beyond the current limits. |
| contradiction | No listed rule fits. Recheck the contract and source. |
| reader_error or invalid_answer | The check failed. The engine withholds a decision. |

The engine prefers the cheapest affordable question distinguishing every survivor. Otherwise it takes a cheapest informative question and minimizes the worst remaining group, then maximizes separated pairs. Names break exact ties. This greedy policy makes no global cost guarantee. `contrast(first, second)` targets just two surviving rules. Unobservable aliases stay unresolved. Costs are positive integers in your units. Input is limited to 256 rules, 2,048 questions, 200,000 cells and 16 million encoded characters. Exact values may be short strings, booleans, small integers, null and lists nested up to two levels. The engine distinguishes True from 1. It assumes deterministic outcomes and cannot estimate label noise.

## Construct candidate programs from examples

~~~python
from origami import Investigator

case = Investigator.lists([{"a": [2, 2], "b": [2], "y": [2, 2]}])
q = case.ask()
if q:
    print(case.probe(q.key))
~~~

Alternatively, save that JSON array in a file and run `origami investigate lists examples.json`. Append an independent observation and repeat. The CLI replays your file as prior evidence. CLI budgets apply to the next suggestions. Use a Python session to accumulate spend. Unresolved stops return exit code 2.

The list grammar tries two traversal sides, five orders and thirteen count expressions. Prior inputs are nonempty integer lists of length at most 16, with absolute values up to one million. Outputs have at most 256 integers. Each new probe costs its combined input size up to five, over keys 0, 1 and 2. Up to 32 prior observations are allowed. `candidate()` returns unverified Python text only for an identified list rule. The library never executes it. Inspect and validate it separately. It assumes integer keys, does repeated scans and can expand outputs. General Python repair and untrusted code execution are outside this interface.

## Teach the distinction

Take a question from `case.contrast` on the original branch. Supply two distinct prompts and two replies checked under the corresponding independent contracts to `case.teaching_pair`. It checks that both predictions match the supplied replies and produces two rows with prompt, JSON-encoded answer, and shared pair ID. See the [complete example](../examples/investigator.py). Both replies cost extra and their trustworthiness is your responsibility. The method makes no external calls and grants no approval. Keep these paired rows together in the teaching split. Reserve new wording, reversals, unaffected capabilities and independent judgments for evaluation. Never use the reported query as an unseen test. See [Evolve](RSI.md) for the rest of a lesson.

Use the existing ProbeSpace API for binary paired experiments. Use Investigator for exact multi-outcome comparisons, manually entered evidence and inspection of competing programs. Identifying the correct rule for a case does not establish that training will teach that rule or preserve existing capabilities.
