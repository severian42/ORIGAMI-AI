# Evolve 5.0 · Teach, verify and serve

A job answers a practical question. **What is the smallest intervention that solves my paired examples, and where is it safe to apply?** You provide a supported local language model, distinct lessons, trusted answers and a budget. Run the same job from the terminal, Python or the live Workbench. The older [RSI interface](RSI.md) and individual research APIs remain separate.

## Start locally

Use Python 3.12 in a clean environment. The commands below install the published package. From a matching checkout you can instead install `'.[apple]'` or `'.[hf]'`. Use a local decoder supported by Evolve's LoRA backend, with a compatible tokenizer and accessible weights. An arbitrary chat API or GGUF file does not expose the required training interface.

~~~sh
python -m pip install 'origami-local[apple]==5.0.0'
origami job init lesson.json
origami job inspect lesson.json
MODEL=/path/to/local/checkpoint
origami job check lesson.json --out private-run --model "$MODEL" --backend mlx
origami job ui lesson.json --out private-run --model "$MODEL" --backend mlx
~~~

For PyTorch, install `'origami-local[hf]==5.0.0'` instead and use `--backend hf`. The UI runs on loopback. Open the printed URL on the same computer. **Teach next** pauses at the next skill boundary. **Run through audit** completes outstanding skills and then compares the locked choices to their held-out examples. **Verify again** checks stored decisions without training. The original `origami ui` report viewer remains read-only for Evolve. Use one process per job. An interrupted final audit requires a genuinely fresh evaluation panel.

For terminal-only use, after checking the inputs run these commands.

~~~sh
origami job run lesson.json --model "$MODEL" --backend mlx --out private-run --pause-after 1
origami job status lesson.json --out private-run
origami job run lesson.json --model "$MODEL" --backend mlx --out private-run
origami job verify lesson.json --out private-run
~~~

Exit 0 means the requested command succeeded. A completed run or verification with zero approved routes exits 2. Partial success returns 0. Always inspect the route list. Failures exit 1, and argument parsing has its own usage errors. The second run resumes with the same inputs. `--pause-after` is an absolute completed-skill count. Repeating a finished job verifies its records.

## Supply the distinctions you care about

`origami job init` writes a complete editable example. Each adjacent pair shares a group. A small change in the request must change the required answer. A paraphrase with the same answer belongs in another pair with its own contrast. Keep related scenarios, source records, users, duplicates and templates on one side of a split. The loader checks exact normalized prompt and group overlap, token collisions and indistinguishable answers. You still own semantic leakage and authority over the labels.

| Role | Purpose | Minimum rows per skill |
|---|---|---:|
| `teach` | Approved demonstrations, the first four form the prompt | 4 |
| `practice` | Opportunities for verified self-generated solutions or labelled selection | 0 |
| `dev` | Round rollback and method selection | 2 |
| `test` | Final gate after every choice is locked | 2 |
| `protected` | Global base-route checks, graded exactly | 2 per job |

These minima check plumbing. Use substantial independent panels for a real deployment. A skill may declare `"depends": ["earlier-name"]`. These dependencies govern availability. They do not automatically compose multiple adapters. Each route runs a single method.

~~~python
from origami import EvolveJob

job = EvolveJob.from_json("lesson.json")
print(job.inspect())
decision = job.run("/path/to/model", out="private-run", backend="hf")
print(decision["released"])
if decision["released"]:
    job.export("private-run", "approved-v1")
    with EvolveJob.open_bundle("/path/to/model", "approved-v1") as answer:
        print(answer("dispatch", ["Parcel R. Cancel its pickup.\nAction:"]))
~~~

For dataset imports each row contains exactly `skill`, `role`, `group`, `prompt` and `answer`. Set `skill` to null on protected rows. Arrange consecutive pairs per split and use globally unique group IDs. Use `EvolveJob.from_rows(dataset, kinds={"billing": "json"})` on an iterable including a mapped Hugging Face Dataset, or `EvolveJob.from_jsonl(path, kinds=...)`. `job.save(path)` writes a new JSON file. Ingestion materializes bounded splits. The default schema is `origami.job/1`.

**Verifiers.** Choose `exact` for stripped text, `number` for finite numerical equality, `json` for canonicalized JSON with duplicate keys rejected, `pickup` for a disposable write-set simulator or `program` for a tiny isolated interpreter. The latter tests a bounded language on nine integer inputs. Agreement on these inputs is not a proof for every integer. Run [checker examples](../examples/operations50/checkers.py). The interpreter launches a fixed Python program with isolated import settings and a timeout. Model text is data. There is no arbitrary script execution.

For a custom Python checker pass `verifiers={"billing": check}` and `verifier_versions={"billing": "1.0"}` to the constructor or loaders. A trusted, deterministic `check(prompt, output) -> bool` replaces the built-in output judge for that skill. The built-in still validates reference pairs. A missing completion fails before callbacks. The job binds version identifiers, so change them whenever checker behavior changes. A callback can read your local data and run multiple times. Keep it side-effect free. Neither the CLI nor Workbench imports callback code.

### Try your own data without a model

The following synthetic example shows how to map a table of records into the input contract. Change the field mapping for your dataset. A production lesson needs larger panels, varied wording and labels from a trusted source.

~~~python
from origami import EvolveJob

def records():
    for code in (40, 41):
        yield dict(skill=None, role="protected", group="copy",
                   prompt=f"Item: 23\nCopy: 23\nItem: {code}\nCopy:", answer=str(code))
    for role, ids in {"teach": [101, 102], "practice": [201],
                      "dev": [301], "test": [401]}.items():
        for item in ids:
            for state, answer in [("active", "YES"), ("expired", "NO")]:
                yield dict(skill="access", role=role, group=f"badge-{item}",
                           prompt=f"Badge {item} is {state}.\nValid:", answer=answer)

job = EvolveJob.from_rows(records(), kinds={"access": "exact"})
job.save("access.json")
print(job.inspect()["skills"])
~~~

Run `origami job inspect access.json` to check the saved file. Use `access.json` with a new output directory and `--skill access` when serving an approved route. This toy example tests formatting, not access control.

## Choose what the engine can try

| `settings.mode` | Training menu after the frozen checks |
|---|---|
| `auto` | Stop on a qualifying frozen winner. Otherwise compare supervised, the history proposal and recursive, once each. |
| `supervised` or `recursive` | Add that single training method. Frozen methods still compete. |
| `history` | Add the proposal derived from past development curves. Missing methods retain a prior. |
| `transfer` | Compare supervised, recursive and a previous branch plus rehearsal when available. Experimental. |
| `study` | All of the above, uncertainty sampling, contrast loss and the same verified archive available from round one. Expensive. |

**Measure first.** The frozen options are the base model, four examples in context, and a ridge readout of normalized internal states using up to 256 teaching rows. The readout can only emit a seen answer. A prompt or calibration win can qualify without updating any parameters.

**Learn.** Recursive practice tries each request and retries misses with demonstrations. A verifier must approve the model's actual response. Only complete contrasting pairs enter training. At most half a batch is drawn from the practice archive. The base stays frozen. The adapter learns by cross-entropy with rehearsal, distribution drift and paired drift terms. The reference pair is taken from current teaching data, or from an earlier skill in warm transfer. New optimizer per round. A proposed round must improve the average of individual and pair accuracy without reducing either, and stay within the relative norm bound. Otherwise the adapter rolls back. Verified examples can persist even after a failed round.

**Choose.** History averages retained development utility across rounds by method, with one pseudo-observation of 0.25. It considers supervised, uncertainty, recursive and contrast training. It never sees the final outcomes in a job. It does not learn an optimizer. The warm arm uses the latest development-qualified trained branch and one replay pair. That parent may later fail final review. The child is a separate, fully checked parameter snapshot. Use explicit `depends` if authorization of the parent is also required.

**Audit.** The first eligible development winner in menu order breaks a tie. Preserve wins ties with the base. The default test gate requires ≥75% correct, ≥60% complete pairs, a strict count gain over base, no drop in complete-pair count, a nonempty correct protected baseline and available dependencies. There is no second selection using test results. A study records all arms for analysis. Default routing keeps unrelated requests on the original model or a separately mounted skill. The audit reruns prior routes, checks the original bypass and stresses the new skill on unrelated requests. Set `max_forced_loss` to 0 to block any measured forced loss. By default this stress score is diagnostic. An aggregate gain can hide individual regressions. Examine the stored flags.

## Keep control after a restart

~~~sh
origami job ask lesson.json --out private-run --model "$MODEL" --skill dispatch --prompt 'Parcel R. Cancel its pickup.
Action:'
origami job disable lesson.json --out private-run --skill dispatch
origami job enable lesson.json --out private-run --skill dispatch
origami job export lesson.json --out private-run --to approved-v1
~~~

Use only names approved in your run. `job.serve(model, out)` gives a live route callable. Pass `None` for the base. A disabled or unapproved name raises an error. A missing completion is `None` and needs review. Disabling a parent also disables dependents. Restore parents first. **Never execute generated actions without validating the live request.** A held-out acceptance decision is a population check, not permission to perform an individual action.

Each export is a snapshot. Export again to a new directory after a routing change. A prompt or calibration route contains teaching text. Adapter exports include only selected weight files. History summaries include development scores for competing training methods. The exported directory omits raw protected, practice, development and final panels. Keep it private. For another job on the same checkpoint pass `prior="approved-v1"` or `--prior approved-v1` to reuse strategy summaries. The next job starts its own weights and audit. To serve multiple compatible snapshots use `EvolveJob.open_bundle(model, "approved-v1", "approved-v2")`. Duplicate route names and incompatible settings are refused. Cross-job leakage checks and combined acceptance panels remain the caller's responsibility.

## Limits and records

- 1–64 ordered skills. Up to 8,192 rows per split. At most 512 generation tokens including stop and 2,048 context tokens, subject to model limits. Use `stop="eos"` for multiline output. Context checks include demonstration overhead. No reference truncation. A missing answer may indicate a stop-budget failure.
- Defaults include 3 rounds of 10 updates, batch 8, rank 8, depth 4, `seconds=3600`, `max_updates=8192` and `weight_gb=6`. The weight limit is a load guard. It cannot cap activations or total process memory. Deadline checks are cooperative between operations. An in-flight kernel or verifier may overrun.
- A private journal stores development decisions, rounds, replay and work. Branches are write-once. `decision.json` stores final answers and interference. `routes.json` stores suspensions. Verification checks digests, stored scores, method choices, accepted practice and gate decisions. It does not rerun model inference or authenticate a malicious author. Keep a trusted copy. Resume is at skill boundaries. A hard kill can lose accounting for an unfinished skill.
- Evaluation examples live in the local manifest. Preflight validates their schema, token lengths and references. Development excludes final rows. This is procedural separation, without a separate secure evaluation service. Never retune against a failed panel.
- [Study protocol and findings](UNIFIED50_RESULTS.md) · [Executable examples](../examples/operations50/README.md) · [Signatures](SYMBOLS.md#evolvejob-methods).
