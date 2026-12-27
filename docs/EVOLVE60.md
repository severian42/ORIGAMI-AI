# Evolve 6 | Teach the next skill

**Local alpha · 6.0.0a1** · [Results](EVOLVE60_RESULTS.md) · [Replicate the experiment](../examples/continual60/README.md) · [Python signatures](SYMBOLS.md#evolvejob-methods)

Suppose both a prompt and a trained model correctly cancel a pickup for Morgan. A second request mentions two customers, changes the recipient, or contains an unrelated note. Which method still works? Evolve spends a limited review budget on examples where the answers differ. It can inherit an earlier adapter, practice a new skill, and leave a better existing system in charge.

## First run

Use Python 3.12 and a local decoder. From this checkout, pick one backend.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[apple]'
# For PyTorch use python -m pip install '.[hf]' instead
origami job init lesson.json --continual
origami job inspect lesson.json
MODEL=/path/to/local/checkpoint
origami job check lesson.json --model "$MODEL" --out private-run
origami job ui lesson.json --model "$MODEL" --out private-run
~~~

The core install, `python -m pip install .`, can create and inspect lessons and verify records without loading weights. **Check inputs** loads the local decoder, verifies token lengths including termination, measures hidden-state access, checks the budget and reports the adapter size. Model loading can consume substantial memory. Set `weight_gb` before running. It limits checkpoint size, not total working memory. Backend auto-detection can be overridden with `--backend mlx` or `--backend hf`.

The Workbench binds to loopback. **Teach next** stops at a skill boundary. **Run through audit** locks all choices before qualification. Inspect the parent column and expand the purchased scenarios. A zero means no observed losses on that panel. Always compare coverage, referrals and failures on new requests. The CLI uses the same job.

~~~sh
origami job run lesson.json --model "$MODEL" --out private-run
origami job verify lesson.json --out private-run
origami job export lesson.json --out private-run --to approved-v1
origami job archive lesson.json --out private-run --to private-history
~~~

A blocked job exits 2. A partially approved job exits 0. Check each route. Exports require an enabled success. Archiving also requires an approved trained parent or existing imported history. A winner that used a prompt alone has no new adapter to inherit. Restart from the same directory to resume completed lessons with matching inputs. Never retry a sealed audit using the same cases after tuning. Use fresh, versioned directories.

## Python

~~~python
from origami import EvolveJob

job = EvolveJob.from_json("lesson.json")
model = "/path/to/local/checkpoint"
run = "private-run"
print(job.run(model, out=run, preflight=True))
result = job.run(model, out=run)
print(job.report(run))
if result["released"]:
    job.export(run, "approved-v1")
if "full" in result["released"].values():
    job.archive(run, "private-history")
~~~

Use these commands and the CLI as alternatives. Both refuse to overwrite an export. For a new job with distinct prompts, protected examples, scenario IDs and route names, call `next_job.run(model, out="next-run", prior="private-history")`. The CLI accepts the same directory via `--prior`. Use the same checkpoint, backend, depth, rank, stop policy and generation limit.

## Bring corrected requests

A row in a split-aware JSONL file or a Hugging Face Dataset needs `skill`, `role`, `group`, `prompt`, `answer`. Keep related requests together. Create separate groups for separate subjects and assign the entire group to one split. A group name is global, including across archived jobs. The engine detects identifiers and normalized duplicates. Review semantic overlap yourself.

| Role | What goes there | Used for |
|---|---|---|
| protected | One or more pairs with skill null | Bypass and forced interference checks |
| teach | Two or more pairs | Supervision, examples, relational axes |
| practice | Zero or more pairs | Model attempts, checked retries |
| dev | One or more pairs | Retain checkpoints and compare methods |
| probe | Groups of 2–16 related requests | Spend review units on distinguishing cases |
| test | One or more pairs | Qualify the locked choice once |

Each ordinary pair is adjacent with two different correct outcomes. Probe groups start with `change="base"`, followed by `same` for irrelevant changes and `flip` for a different answer. Each member has the same positive integer `cost`, charged once per group. A separate external panel belongs outside the job.

~~~python
job = EvolveJob.continual(
    "my-cases.jsonl",
    kinds={"dispatch": "pickup"},
    settings={"review_budget": 3, "max_lost": 0, "max_harm": 0},
)
~~~

For corrected failure logs use `EvolveJob.from_feedback(items, kinds=...)`. Each ordinary item has `skill`, `role`, `group` and two objects named `case` and `counterfactual`. Each contains a `prompt` and a trusted `verified_answer`. Historical model guesses are ignored. Probe items use a list of `variants` with prompt, answer and change. Alternatively pass a trusted `probe(item)` callback generating those variants. The developer or environment supplies the expected effects. Evolve chooses what to review within that pool.

Built-in checkers cover exact stripped text, decimal equality, JSON, disposable pickup transactions and a small fixed arithmetic language. Supply `verifiers={"dispatch": check}` and `verifier_versions={"dispatch": "v1"}` for a deterministic, side-effect-free Python checker returning a strict bool for (prompt, answer). Pass these callbacks again at verification. They are never serialized or executed from a manifest. Use a compatible built-in reference type for pair validation. Use a private, trustworthy environment. Never execute generated code or send unreviewed actions to a live service.

## How an adapter inherits experience

1. Read up to 12 teaching pairs through the frozen decoder. Normalize the last prompt states immediately before the final block. Normalize the difference within each pair, storing the resulting rows as a matrix X.
2. Compare the new directions X with each eligible earlier skill Y using the normalized overlap of their uncentered second moments.

   `score(X,Y) = ||X Yᵀ||²_F / (||X Xᵀ||_F ||Y Yᵀ||_F)`

   A common orthogonal change of coordinates preserves this score. Swapping the two examples also preserves it. This is a similarity heuristic. Opposite meanings can have identical scores. The most recent eligible parent wins an equal score. No parent means a fresh adapter.
3. Rehearse the parent's first teaching pair while practicing the new task. Only fully verified contrasting model responses can be sampled as practice pairs. Candidate optimization can cross a flat development round within its norm limit. A checkpoint must improve combined individual and paired accuracy without reducing either measure. Restore the best retained state before scoring. The original weights stay frozen.
4. Each skill compares the original decoder, four demonstrations, a ridge readout and the trained branch. The readout can emit only a seen answer. The adaptive path trains one branch per skill even if the eventual winner uses no adapter.
5. Review groups where candidates disagree, emphasizing close scores and disagreement about whether a relationship changed. Discount pairs already separated and divide by group cost. The reward averages per-answer success and whole-group success, minus a configurable harm penalty. Equal final scores prefer the original, prompt, readout, then adapter. The review budget limits groups graded for selection. It does **not** limit inference to those groups. All predictions cost compute. The offline manifest contains reference answers, so separate evaluation is procedural.
6. Seal choices, qualify them, remount each approved route, and check the base bypass. Forcing an adapter onto unrelated requests is a diagnostic unless `max_forced_loss` is set. The application chooses the route. A routed collection and a single model that remembers all lessons are different capabilities.

## Choose how to inherit

Set `settings["inheritance"]` to `recent` for the most recent eligible skill, `anchor` for the first eligible one, `reset` to start fresh, `replay` to rehearse a geometry-matched pair without inheriting weights, or `geometry` for the experimental geometric match with rehearsal. The editable CLI starter chooses `recent`. Omitting the setting in a schema 2 manifest runs the geometric research policy. Benchmark mode evaluates every strategy and requires the geometric primary. The report uses `full` to identify the trained branch of the configured policy. The parent name describes the attempted training even when a frozen method wins.

## Keep a stronger incumbent

The default gate requires 75% individual and 60% complete pairs, strictly more correct responses than the base, no pair-count loss, a nonempty correct protection baseline and approved dependencies. Defaults permit zero lost correct answers and zero harmful answers on qualification. In pickup tasks, harm counts wrong executable transactions. In other tasks it counts each incorrect non-null completion. Missing outputs still reduce accuracy. Set explicit limits for your domain.

If you already have a parser, prompt or production model, attach a dictionary `skill["incumbent"]` mapping **every** qualification prompt to its recorded prediction or null before creating the job. Evolve excludes this field from development. The candidate also has to beat that incumbent's correct count, match its pair count, stay within the loss allowance and avoid increasing harm. On rejection keep the incumbent in your application. The engine never executes it.

For live serving, use a checker that can verify a new request without looking up a hidden evaluation label. The following function expects your own read-only validator.

~~~python
def answer(job, model, run, route, text, validate):
    with job.guarded(model, run, validate=validate) as ask:
        return ask(route, [text])[0]
~~~

The checker receives (route, prompt, generated text). A non-true result, missing text or checker exception yields a review action with no answer. A disabled or unknown route raises an error. Raw `serve`, Workbench Ask, and a serving bundle are inspection interfaces. They do not install a domain validator. Use `job.route(run, route, enabled=False)` to disable a skill and its dependents. Restore parents first. Snapshots already distributed are independent.

## Compatibility and boundaries

| Path | Evidence | Boundary |
|---|---|---|
| Core | Python, CLI, Workbench | NumPy and trusted local records for verification |
| MLX | Qwen2.5-0.5B and SmolLM2-360M | Actual local training and restart experiment |
| HF / PyTorch | Tiny dense Llama test fixture | Functional path, no equivalent large benchmark claim |
| Arbitrary GGUF, opaque API, unsupported projection layouts | No training path here | Run preflight before committing resources |

All live jobs use private local storage. The journal includes raw answers and hidden-state measurements. A serving export may include demonstration text. A training history holds accepted adapter weights, development scores, verified practice examples, first rehearsal pairs, provenance, costs and overlap fingerprints. Inside a job, a parent qualifies on development alone. Its final outcome is unknown until all choices lock. Archiving admits enabled, approved, nonzero learned branches across jobs. Snapshots are immutable by convention, checksummed and version-bound. A digest cannot authenticate a dishonest author. An archived parent is a training input. To serve older skills too, retain their serving bundles and use `EvolveJob.open_bundle` with compatible settings.

For the earlier paired interface see [Evolve 5](UNIFIED50.md). For operator-specific research use [NEXUS](NEXUS.md). For full experimental assumptions and costs see the [study](EVOLVE60_RESULTS.md).
