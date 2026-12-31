# Can you remove a useful instruction?

[Did the model hear the difference?](CONTRAST.md) Measure which score changes are shared across requests, check opposite decisions in two formats and try the optional training loss before drawing conclusions about transfer.

A reporting assistant sees "how many" and counts records. Sometimes the question asks for a total across those records. Let the model try a general instruction and a more specific one. Check both on the same requests. Combine what helped, then test the winning instruction on fresh requests. Train on independently correct answers with the instruction removed. Finally, restart the model and check whether it can do the work alone.

Use an isolated environment for this experimental feature.

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/harness.py
~~~

The [offline walkthrough](../examples/harness.py) uses a deterministic editor and solver. It constructs a real Evolve job from two verified pairs without training a model. Run the [regression tests](../tests/test_harness.py) for examples of automatic rejection.

## Connect a local model

Install the matching extra with `python -m pip install 'origami-local[apple]==11.6.0'` or `python -m pip install 'origami-local[hf]==11.6.0'`. Use a trusted, locally loaded causal language model and its chat tokenizer. Follow [model loading](../examples/model_tasks.py). Supply four disjoint groups of requests plus protected examples. In this example the application supplies flat dictionaries mapping IDs to plain requests. Its reviewed answer key stays outside the generation callbacks.

~~~python
from origami import Evolve
from origami.evolve.harness_text import TextHarness

io = TextHarness.local(model, tokenizer, backend="mlx",  # or "hf"
                       answer_tokens=32, edit_tokens=128)
loop = Evolve.harness(scope="reports/model-a/checker-v1", budget=2000, rounds=3)

def check(key, answer):
    return answer.strip().casefold() == expected[key].casefold()

result = loop.discover(practice, confirmation, solve=io.solve, edit=io.edit, verify=check)
print(result.adopted, loop.usage, io.calls, io.prompt_tokens, io.output_tokens)
if loop.strategy:
    lessons = loop.lessons(teaching, solve=io.solve, verify=check)
    rows = [lesson.training_row() for lesson in lessons]
    print(len(rows), sum(lesson.rescued for lesson in lessons))
loop.save("session.json")
~~~

Use `Harness.load("session.json", scope=...)` from `origami.evolve.harness` to continue. Repeating discovery on new cases starts from the last confirmed strategy. A failed attempt keeps the incumbent. An empty library means the model should keep working unaided. The host decides whether a strategy may be used. Confirmation only authorizes collecting separate teaching examples.

### What gets measured

1. `solve(tuple_of_prompts, strategy)` returns an aligned list or tuple of complete answer strings. The empty strategy runs the ordinary model. A checker must return a Python boolean per answer. Give separate callbacks their least necessary access. These are trusted Python callbacks running in one process.
2. `edit(review)` receives the practice inputs, prior library and immutable results. The general and domain editors see the same incumbent. Composition sees their attempts and per-request verdicts. Return text up to 2,048 characters, or `None` to skip. TextHarness shows the model up to four observations per edit with excerpts. Inspect the prompt if critical fields are long. Never execute generated text as code. Use a closed data schema if the model controls a tool.
3. The highest practice score wins, ties favor earlier trials. Only this candidate faces confirmation against the incumbent. Each split needs `min_gain` extra correct answers (default one). That is a search filter. It carries no statistical guarantee. Keep final testing separate. A gain here can include losses.
4. `lessons` includes verified guided answers and marks which corrected an unaided failure. Each training row carries only the unhinted input and answer. No fallback label is invented. Supply real opposing groups and separate dev, test and protected cases to [EvolveJob](../examples/harness.py). Run the prepared job via `job.run(model_path, out=output_directory, backend="mlx")` on compatible hardware. Check the model's tokenizer and task contract. A single verified example does not make a pair.
5. Reload the candidate separately. Do not expose editor context, examples, demonstrations, calibration values or cached activations. Freeze the predictions before opening reference labels. Score with the same checker, including an ordinary training control at equal optimizer work.

~~~python
report = loop.audit(test, protected,
                    plain=baseline_predictions,
                    assisted=guided_predictions,
                    cold=reloaded_predictions,
                    verify=check)
print(report.recovered, report.forgotten, report.passed)
~~~

The plain and cold dictionaries cover test plus protected IDs. Assisted covers test only. The report counts a recovery when the initial answer failed and both assisted and cold answers passed. The diagnostic requires net gains from assistance and cold prediction, one such recovery, at least one baseline success protected, and zero protected losses. Inspect `new_losses` for changes within the target task. An audit seals this instance, even when the checker fails during grading. Save it again at a new private path. No automatic model promotion, training or replacement occurs through this diagnostic. Independent application gates still apply.

### Costs and trust

Each search reserves 4× practice size + 2× confirmation size even on early exits. Teaching reserves two solves per request. Up to three editor callbacks run per round. A callback can itself issue multiple queries. Bound model calls, input length, timeouts and independent checks at the host. The text bridge rejects truncated solver output and skips incomplete edits. Budget covers solver cases only. Audit grades precomputed responses. Charge their generation separately.

The session rejects repeated IDs and normalized exact prompts within its history. Split related business events, entities, hidden labels, templates and paraphrases externally. Callbacks can bypass isolation. The session cannot establish that an alleged cold model was really restarted. Keep the snapshot private. It contains accepted instructions and hashes of earlier cases. Checksums detect accidental changes. Copies can be replayed. Use a single writer and independent audit records.

### Closed answer sets

For tasks with aligned actions, `origami.evolve.harness_scores.best_for` picks a source for each clause by correct uses minus false positives on practice. Always test the complete proposal again. `balanced_offset` estimates a fixed bias vector from separate anchor logits with a known uniform class prior. Only use it when that assumption is justified. Compare against calibration alone. Remove the vector before cold testing. Neither helper is required for ordinary text discovery.

The design adapts the general and domain proposal, probing, composition and persistent experience ideas in [Harness²](https://github.com/google-research/harness2). Evolve uses independent feedback during selection and can train a local adapter. This implementation has no Google package dependency, agent shell or plugin executor.

## What happened on a local model

One pilot used the same 8-bit LFM3-1.7B model to edit and solve a reporting task on Apple MLX. It had to select an operation from six names, given the request and target field. The study used 360 human [WikiSQL](https://github.com/salesforce/WikiSQL) questions, balanced by operation with one per page. This is a narrower task than generating SQL.

Long instructions failed. The accepted proposal repeated two action names and used offsets fitted to a separate balanced set. The model answered 210 requests correctly before editing and 231 with the proposal. An Evolve adapter trained on independently verified guided answers reached 236 and 241 across two seeds with the guidance and offsets removed. Training on verified answers from calibration alone reached 242 twice. A keyword baseline reached 247. Equal numbers of optimizer steps still leave extra work for discovery.

These results support checking the effect of a strategy after removing it. There is no demonstrated advantage here for generated wording over calibration alone. Changing the presentation substantially reduced accuracy. One protected answer changed in a batched run. A single-request replay showed no lost protected answers. Check the actual deployment batch settings. Keep the parent model available.
