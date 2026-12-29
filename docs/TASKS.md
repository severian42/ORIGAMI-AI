# Bring your own task to Evolve

A useful lesson can be a question. Suppose two suppliers both send the date `07/05/2026`. Does it mean July 5 or May 7? Look up how each supplier printed a **known February date**. A previous import can teach Evolve which question works. Each supplier still gets a fresh lookup and a separate check against a ledger.

**New in 11.4.** Install the package in a clean Python 3.12 environment. For the example scripts, unpack the [matching example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.4.1.zip) and run the commands from its top directory. Applications using the Python API can skip the archive.

~~~sh
python -m pip install --upgrade origami-local==11.4.1
python examples/verified_tasks.py
~~~

The [offline example](../examples/verified_tasks.py) checks opposite conventions. The first decision evaluates four predictions. The next one evaluates two, still reads the new supplier's statement and reaches the opposite conclusion. The example reopens the journal and tests a third date. The candidates and reference facts are supplied by the example. No LLM or weight update is involved.

## Pick the smallest useful step

| What you have | What to use | What you supply |
| --- | --- | --- |
| A model and a labeled split | `task.run(..., audit=True)` | Input fields, model callback, targets |
| Answers with many valid forms | `verify(row, answer)` | An independent behavioral check or rubric |
| Two or more plausible explanations | `choices`, `predict` and `observe` | Candidate rules and permitted measurements |
| A new task built from old ones | `task.solve(..., parts=..., compose=...)` | A composition function and a new check |
| A reason to update a model | `task.training_rows(...)` | Approved prompts, separate training job and untouched tests |

A run can check and remember an output. A later run in the same family can reuse which question to ask. Changing the model itself takes an explicit training step. Choose the step that solves your problem.

## Check an existing model

Install `python -m pip install 'origami-local[apple]==11.4.1'` on Apple Silicon or `python -m pip install 'origami-local[hf]==11.4.1'` for PyTorch. The [local model example](../examples/model_tasks.py) reads two orders, including one with a corrected quantity. Provide your own trusted local model directory and a fresh journal path. Pick one command.

~~~sh
python examples/model_tasks.py /path/to/mlx-model orders-mlx.sqlite --backend mlx
python examples/model_tasks.py /path/to/hf-model orders-hf.sqlite --backend hf --device cpu
~~~

The program exits 2 if either case fails. Try `--device mps` or `--device cuda` on a compatible PyTorch install. Some chat templates use a reasoning preamble. Use `--no-thinking` only with a template that supports it, or choose a suitable `--tokens` budget before evaluation.

If you already have a model and tokenizer, keep them loaded. This example uses a single-device Transformers causal model in eval mode. For MLX load with `mlx_lm.load` and use `backend="mlx"`.

~~~python
from origami import Evolve

task = Evolve.task("private/orders.sqlite", scope="orders/model-a/prompt-1/check-1")
generate = task.generator(
    model, tokenizer, backend="hf", max_tokens=96,
    prompt=lambda text, choice: "Return only JSON with integer quantity. Order: " + text,
)
rows = [{"id": "case-1", "note": "Pack two instead of six.", "truth": {"quantity": 2}}]
report = task.run(
    rows, request="note", target="truth", generate=generate, decode="json",
    audit=True, token_limit=96, total_tokens=96,
)
print(report["passed"], report["diagnoses"], report["totals"])
~~~

Only `note` goes to the generator. The verifier sees the target. An audit records outcomes and costs, including failures. It never creates a reusable answer, question preference or lesson. An audit can test **existing** practice history. Use a separate clean journal for a cold control. Reserve a new independent panel after changing your prompt or scoring.

### Connect other backends

Write a callback that accepts the selected input, the interpretation name and the remaining output allowance. A rule engine, local service or another model can use this same boundary.

~~~python
from origami import Draft

def generate(text, choice, left):
    result = my_backend(text, choice, max_new_tokens=left)
    return Draft(
        result.text, result.output_tokens, result.seconds,
        prompt_tokens=result.input_tokens, cached=result.from_cache,
        truncated=result.hit_length_limit,
    )
~~~

Enforce time, token and resource limits in your backend. The built-in generators use greedy decoding, enforce an input limit (default 4,096 tokens) and reject a length cutoff. Use `chat=False` for raw completions. An explicit `delimiter` accepts the prefix up to its first occurrence. Choose it only if your protocol guarantees a unique terminator. A custom callback owns its stopping policy and usage reporting.

## Bring your dataset

`run` accepts a local UTF-8 CSV, JSONL or NDJSON path, a list, a generator of mappings, or a Hugging Face Dataset split. For a DataFrame use `frame.to_dict("records")`. Choose one split and a bounded slice. Map the columns directly.

~~~python
report = task.run(
    split, key="ticket_id", request=["subject", "message"],
    group="thread_id", target="intent", generate=classify,
    limit=64, total_tokens=2048, audit=True,
)
~~~

- `request="message"` passes one value. A list passes a dictionary with only those fields. Keep targets, expected results and private metadata out of the selected fields and closures.
- `key` defaults to `id`. Use immutable string or integer IDs. `key=None` derives IDs from the exact JSON input, so identical inputs collide. Supply explicit IDs when different contexts can have identical text.
- Use `group` to keep related revisions, customers or source documents on one side of the practice/audit boundary. The check covers declared identities in one journal, including blocked attempts and retirements. It cannot discover semantic duplicates, another journal or a mislabeled group. Keep your own global split manifest.
- Supply either `target` or `verify`. CSV values are strings. Use structured JSON labels in JSONL or translate labels explicitly. Map integer class IDs to the same representation as model outputs. Use `evidence="review_id"` if the independent check has a separate identity. Each review is single use.
- By default Evolve checks text exactly. `decode="json"` accepts one complete JSON value. Object field order is irrelevant. Types, list order and extra fields matter. `decode="json_fenced"` also accepts one whole Markdown fence, with or without a `json` tag. Both reject duplicate fields, nonfinite numbers and extra prose. Stored JSON is canonical. A callable `decode` affects scoring and prediction while preserving the original text for recall.

For example, if any permutation is valid, check the relationship directly. This complete base-package example allows a different order but catches a lost duplicate.

~~~python
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from origami import Draft, Evolve

def check(row, answer):
    if type(answer) is not list or any(type(x) is not str for x in answer):
        return "invalid_items"
    return "pass" if Counter(row["items"]) == Counter(answer) else "wrong_inventory"

with TemporaryDirectory() as tmp:
    task = Evolve.task(Path(tmp) / "pick.sqlite", scope="inventory/v1")
    report = task.run(
        [{"id": "box-1", "items": ["red", "blue", "red"]}],
        request="items", verify=check, decode="json",
        generate=lambda items, choice, left: Draft('["red","red","blue"]', 9, cached=True),
    )
    assert report["verified"] == 1
    print(task.recall("box-1"))
~~~

Require the exact string `"pass"`. Return a short failure code otherwise. For execution-based tasks the caller owns isolation. Evolve treats text as data. Use checks that directly measure the capability you need. The inventory check above says nothing about whether the output is sorted.

### Input isolation

**Since 11.4.1**, `task.run` snapshots each record as the iterator yields it. Every call to `choices`, `known`, `generate`, `predict` and `observe` gets a fresh copy of the selected input. A generator may sort a list or reverse a grid in place. Other candidates and `verify(row, answer)` still see the original data. The same rules apply during an audit.

Use plain records such as nested dictionaries and lists. Python's `copy.deepcopy` must produce independent copies of mutable fields. If a snapshot raises an exception, the slice stops before generation and reports the row number. With `verify`, the whole row must be copyable. With `target`, only the selected inputs need copying and the target is compared by fingerprint. For large tensors or live resources, pass stable IDs and keep a separate authoritative reference. Reduce `limit` to bound memory use.

Callbacks are trusted local Python. Keep shared globals, closures, custom copy behavior and external state under your control. A custom decoder should return fresh values. The lower-level `task.solve` interface accepts your own callbacks directly and has no dataset row to isolate.

**Upgrading from 11.4.0?** If your callbacks edited inputs or your iterator reused mutable buffers, rerun affected audits with the original data. Check active answers with `task.replay(check, required=expected_ids)` using an independent reference. Replay is read-only. Withdraw bad records using `task.retire(key, reason="failed_recheck")` before exporting lessons. Upgrading leaves old journals and weights unchanged.

## Ask for missing evidence

Use the [date example](../examples/verified_tasks.py) as a starting point.

1. Supply one to eight `choices`, or a function that proposes them from the input. `known(input)` can select an option using trusted metadata. Every selection still goes through the verifier.
2. Define `probes={"question": cost, ...}` with positive integer prices. `predict(input, decoded_answer, keys)` must give a list in the requested order. Keep these predictions separate from the actual observations.
3. `observe(input, key)` reads only the question chosen. Answers are compared exactly. A contradiction or unresolved tie defers the decision. Use exact measurements here. Noisy or subjective answers need their own scoring and abstention policy.
4. Set a stable `family` for comparable decisions. The default learned policy can reuse up to two successful probe names, recomputes their predictions and checks current prices. `policy="adaptive"` evaluates all affordable probes afresh. `"fixed"` tries the first affordable one. `"first"` checks the first candidate directly. Compare these on the same inputs and count prediction work as well as reads.
5. Inspect `observations`, `survivors` and, when available, `next_question` in each record. Choose the independent verification cases before choosing questions. A fresh name alone never makes evidence independent.

## Bound the work and interpret the result

The defaults are 128 rows, 2,048 output tokens, one observation and 64 observation units per decision. Set `limit` (1–4,096), `token_limit`, `max_reads` (0–128) and `budget`. `total_tokens` and `total_units` apply across the slice. Cached tokens consume the logical allowance. No remaining observation units still permits tasks needing no reads. Explicitly cap expensive callback work.

| Field | Meaning |
| --- | --- |
| `ok` | All rows in the selected slice passed. `limit_reached` means the slice filled. More data may remain. |
| `passed` / `verified` | Successful decisions including audit / admitted practice answers in this run |
| `diagnoses` | Outcome counts, including truncation, malformed JSON, wrong answers, exhausted budgets and checker errors |
| `stop` / `unattempted` | Why the run stopped early and which selected IDs were skipped |
| `totals` | Logical tokens, fresh and cached usage, unknown calls, predictions, reads and review work. Host setup and unreported costs require separate accounting. |

Each attempt commits separately. A callback error can leave an attempted ID in the journal. Inspect `task.history()` before resuming. Do not blindly resubmit the same rows. Each write rechecks the local history. Use bounded slices and one writer. Use the journal for curated decisions. History validation grows with the number of prior decisions.

## Move from practice to learning

To compile verified practice directly into an `EvolveJob`, provide a skill name and pair IDs. `training_rows` then emits adjacent groups in the job schema. Their only role is `teach`. Supply at least two teaching pairs and author separate development, test and protected pairs. The [runnable returns example](../examples/verified_tasks.py) prepares the complete job offline, including these three panels.

~~~python
from origami import EvolveJob

teach = task.training_rows(prompts, pairs=pair_ids, skill="returns")
job = EvolveJob.from_rows(teach + dev + test + protected, kinds={"returns": "exact"})
print(job.inspect())
~~~

The job validates its own panel and checker requirements. Preparing it starts no training. Confirm the responses are semantically correct and define how each will be checked under the new skill. Keep the receipt from `task.lessons(prompts)` with your training records.

Use a separate practice split with `audit=False` to admit checked answers. Keep the journal private. It contains results, permitted observations and identifiers. Bind its `scope` to the model, task, prompts, dependencies and verifier revisions. Use a new file when those change.

- `task.replay(check, required=expected_ids)` checks exactly the active set. The callback receives an ID and stored text. Missing, extra, empty or failing sets fail replay. `task.retire(key, reason=...)` also withdraws dependent compositions.
- `task.lessons(prompts)` joins a mapping of active IDs to explicit prompts and produces receipt-bearing examples. `task.training_rows(prompts)` produces `prompt` and `answer` records. Pass `pairs={id: pair_id, ...}` for two-example contrasts with different responses. Review each pairing for meaning. Build separate selection, preservation and sealed evaluation panels for the [training workflow](DEVELOPER_GUIDE.md). Retiring a record cannot retract weights already trained from it.
- `task.assess(...)` compares paired gains, regressions and projected cost savings. `task.workbench("private/report.html")` writes a static report to a fresh path. It omits answers but includes identifiers and reason codes.

Only the controls and records transfer automatically across domains. The quality of proposals, observations and verification determines whether a new task is solvable. For program composition see [Coding Engineer](CODING_ENGINEER.md). For standalone experiments with exact competing rules see [Investigator](INVESTIGATOR.md).
