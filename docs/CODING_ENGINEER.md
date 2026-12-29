# Teach your coding assistant which test to ask for

**New in 11.4.0** · Coding Engineer and [task sessions](TASKS.md) share a journal format. You can now request follow-up observations, account for cached drafts and check the exact set of expected keys on replay.

A billing job totals groups of three. The examples you have all contain exactly three entries. Does the old system drop a short final group? A later job for returns might use the opposite convention. Reuse the question. Read the answer again.

Install `python -m pip install origami-local==11.4.0`. Get the example scripts from the [11.4.0 source archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.4.0.zip). Run `python examples/coding_engineer.py` for a complete offline example. It uses two reviewed snippets, an independent legacy reply and separate acceptance cases. It does not run model-authored code. [Read the example](../examples/coding_engineer.py).

## A private session

~~~python
from origami import Evolve

engineer = Evolve.engineer("local/jobs.sqlite", scope="billing/model-a/schema-2")
print(engineer.progress())
~~~

Scope binds your model, oracle and contract versions. Choose a new file when any changes. Give each accepted program an immutable, versioned key. Close over only authorized operations. The host controls model loading, deadlines, source size, memory and verification. No model weights are bundled.

## What one attempt costs

Call `engineer.solve(key, choices, ...)` with one to eight named interpretations. Read trustworthy metadata first and pass `known=` when available. If you can establish that all alternatives are interchangeable for the requested output, `equivalent=True` uses the first one. It still needs independent review. Never infer equivalence from a finite sample alone.

| Argument | Host responsibility |
|---|---|
| draft(choice, remaining_tokens) | Return `Draft(source, tokens, seconds)`. Track actual generated tokens and generation seconds, including incomplete attempts. Mark truncation with `truncated=True` and cache replay with `cached=True`. Report `prompt_tokens` separately. Enforce the remaining cap inside the backend. |
| family, probes | A stable name for a recurring ambiguity and a mapping of named questions to positive integer costs. Use consistent semantics across jobs. |
| predict(source, keys) | Return a list of exact typed results, one for each requested key. Run untrusted proposals only in a dedicated isolated worker with no privileges. This library supplies no sandbox. |
| observe(key) | The default allows one read. Set `max_reads` for follow-up observations. Raise if unavailable. A null answer is a real observation. |
| verify(source), evidence | Independently check the complete implementation. Return exactly the string `"pass"` on success, or a short failure code. Give each review a fresh ID and use genuinely separate evidence. |
| parts, compose | Map a choice to an ordered list of earlier keys. If every dependency is active, `compose(choice, tuple_of_sources)` constructs a new candidate. Otherwise the host generates that choice. Every assembled candidate is checked again. |

The default policy tries up to two recently successful questions at the lowest current price. It recomputes predictions and scans the other affordable questions when the first group cannot separate every alternative. `policy="adaptive"` starts from all affordable probes, `"fixed"` tries the first affordable question, and `"first"` tests the first proposal without investigation. The input budget prices live observations. Predictions, reads, generation, review and elapsed time are recorded separately. Cap host work independently. The journal records only reported token use. A callback that fails before reporting may have incurred additional costs.

A single surviving draft still requires verification. When two alternatives remain indistinguishable the engine defers. A contradiction or callback failure prevents admission. An accepted program is inert text available through `recall(key)`. Keep a stronger external audit before using any result in production.

## Diagnose, replay and consolidate

- Call `engineer.diagnose(expected, rival, observed)` with three dictionaries keyed by the same inputs. Failure on cases shared by both rules suggests checking implementation and output format first. `matches_rival` is a stronger finding than one disagreement. This classifies observed behavior within the supplied cases.
- Use `engineer.replay(check)` after restarting. The callback receives a key and its source and returns the same status codes as verify. Replay is read-only. Pass `required=expected_ids` to detect missing and unexpected records. Explicitly retire a broken version with `engineer.retire(key, reason="...")`. Dependent programs are withdrawn transitively.
- To train offline, `engineer.lessons({approved_key: training_prompt})` returns checked source, prompt and origin receipt. Connect this to a full-response trainer. It does not create an independent evaluation split. Keep related cases and protected successes out of the training data.
- After restarting the candidate with memory disabled, call `engineer.assess(before, after, required=..., setup=..., old_cost=..., new_cost=..., uses=..., evidence=...)` with booleans by identical case ID. Charge acquisition and training as setup and use one unit for both serving costs. A lost answer or missing required success vetoes consolidation. Otherwise savings must exceed setup at the given horizon. This is advisory. A trained candidate is never automatically loaded or deployed. A separate held-out gate must check any desired absolute floor, gains and uncertainty.
- Use `engineer.workbench("decisions.html")` with a new path for a local summary. It excludes source text. Job names, evidence IDs and review reasons may still be sensitive.

## Trust boundary

Use a private local filesystem and trusted checkpoints. The SQLite log contains approved code, probe results and decisions. The digest chain helps detect accidental changes. It is neither authenticated nor protected against a prior snapshot. Save the head externally if rollback matters. Retiring a revision removes it from active use, not the audit history. A fresh evidence ID cannot prevent semantic reuse or join separate sessions. External side effects are outside the transaction. Run one writer at a time. Do not call back into a writing operation. This bounded implementation scans the journal per operation and targets small local studies.

[Finite investigator](INVESTIGATOR.md) · [General training workflow](UNIFIED.md) · [API signatures](SYMBOLS.md)
