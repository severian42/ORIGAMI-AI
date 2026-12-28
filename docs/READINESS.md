# Will my application work?

A print shop gets a revised ticket. The proof says **print**. The customer will **collect**. If the model understands the first field and guesses the second, a courier turns up for no reason. Track both fields and the whole ticket.

| Question | How to check | What a pass means |
|---|---|---|
| Was this decision reproducible? | `verify` | The recorded evidence supports the decision, including a rejection |
| Can I call every required skill? | `ready` | Every named route is active, with the correct prerequisite revisions |
| Does deployment behave like qualification? | `audit` | Cold calls reproduce saved answers alone, mixed, reversed and duplicated |
| Does it work on other language? | `evaluate` | Inspect complete jobs, wrong answers and deferrals on your separate panel |

These checks cover explicit routes. Your application owns routing, ground truth and actions. A model draft never dispatches a print job.

## 1. Start with the installed package

Use Python 3.12, an isolated environment and a local checkpoint. Install one extra. When testing a release candidate, substitute the path of the supplied wheel, for example `python -m pip install '/path/to/origami_local-10.0.0-py3-none-any.whl[apple]'`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable); assert sys.prefix != sys.base_prefix'
python -m pip install 'origami-local[apple]==10.0.0'
# For PyTorch use 'origami-local[hf]==10.0.0' and set BACKEND=hf
export BACKEND=mlx
export MODEL=/path/to/local/checkpoint
origami runtime doctor --backend "$BACKEND" --model "$MODEL"
origami runtime workshop shop
cd shop
origami runtime inspect course.json --model "$MODEL" --backend "$BACKEND" --history mastery --mastery 0.5
```

If you use uv with Conda active, name the destination explicitly. For example, `uv pip install --python .venv/bin/python 'origami-local[apple]==10.0.0'`. Creating a virtual environment alone does not select it. On Windows see [PowerShell setup](START.md#install-and-open-the-workbench).

`doctor` first checks packages, then tries a device operation. A checkpoint path adds a local layout check and a model load with the default weight limit. A device error on a Mac with MLX installed means check Metal permissions and binary compatibility. An unsupported checkpoint needs a compatible model or backend. Run `inspect` with the actual settings to check prompt lengths, model support and budget.

`course.json` is the complete editable course. `external.json` stays outside every training and selection step. Both are synthetic. Use a **new directory** per experiment. Training may take minutes. Check the inspected budget first.

## 2. Train, resume and read the decision

```bash
origami runtime train course.json --model "$MODEL" --backend "$BACKEND" --history mastery --mastery 0.5 --run learning --pause-after 1
origami runtime train course.json --model "$MODEL" --backend "$BACKEND" --history mastery --mastery 0.5 --run learning --require print --require courier
origami runtime verify course.json --run learning
origami runtime ready --run learning --require print --require courier
origami runtime status --run learning --require print --require courier
origami runtime dashboard --run learning --out report.html --require print --require courier
origami runtime pairs --run learning --course course.json --out private-pairs.json
```

Run the lines separately. The first `deployment` block in `train` and `status` gives required coverage, inactive attempts, selected methods, errors and forced losses per lesson. Null unknown counts mean ambiguity has not been measured. `evaluate` supplies observed unknown counts. **Exit 2 with a JSON readiness report** means the requested coverage failed. A diagnostic on stderr instead signals an input or execution error. Training also exits 2 with no active routes. A first lesson can be blocked and the second command can still resume. Without `--require`, a partial application can return success. `ready` also works before the first lesson. An empty `recheck` verifies zero answers.

Each required field is `active`, `missing`, `blocked` or `disabled`. A previously active revision can remain available when a newer attempt fails. Read `revision` alongside `latest`, `latest_reasons`, `blocked_at_attempt` and `unavailable_dependencies`. Re-enabling a parent does not approve a rejected child. The dashboard excludes prompts and outputs. Keep runs, private pairs and external records private.

### A rejection you can explain

Suppose the base withheld 24 answers. A candidate fixes 22, asserts two wrong answers and loses zero previously correct protected answers. One of two families passes the five mastery checks. With `--mastery 0.5` the family gate passes. **Harm is 2/24 and the limit is zero.** Even 35 correct out of 36 can be blocked by one wrong assertion. A withheld answer lowers accuracy, even when it incurs no assertion harm.

- `lessons[].gates` shows actual count, denominator, comparison, cutoff and pass status. Null denotes unrecorded data or an inactive limit. Ordinary verifiers count **all** incorrect non-null drafts as harm. The pickup verifier counts incorrect drafts with an effective write. `max_lost` counts previously correct answers that became wrong or unavailable. Forced loss concerns protected requests under deliberately wrong routing.
- `transitions.matrix` maps base outcomes to selected outcomes. `new_wrong` counts previously correct or withheld answers now wrong. `problem_pairs` uses one-based indices. `pairs --course` adds group IDs and both outputs, including rejected candidates. Omit the course for positional results across the whole ledger.
- `learning` separates the starting development score, native checkpoints, alternative receiver and retained rounds. Starting with 33 correct and ending with 33 can hide both repairs and regressions. Inspect `native_changes` and the reference revision. `foundation course.json --run learning --model "$MODEL"` replays the approved first native checkpoint against the frozen and active routes on qualification data. This is a post-selection diagnostic. It requires a saved first native revision. A rejected or receiver-only foundation has no native artifact.
- `costs` uses `origami.cost/1`. `work` excludes setup and replay. `measured_work` adds both. Lesson time already includes replay. `measured_seconds` adds the setup time for each invocation that committed work. Counts include rejected lessons, attempts, retries, rehearsal draws, discarded rounds and updates outside deployed native candidates. These views overlap. Missing legacy costs are null. Add your own process timing for installation, failed or interrupted launches, read-only resumes, serialization, separate evaluations and serving.

## 3. Test unfamiliar language even if a skill is unavailable

```bash
origami runtime evaluate course.json --run learning --model "$MODEL" --backend "$BACKEND" --panel external.json --out answers.json
origami runtime recount external.json answers.json
```

The workshop tests four combinations of print and delivery decisions under changed format, changed vocabulary, both changes together and missing information. Its simple baseline recognizes familiar words. The same prompts go to the frozen model and the active routes. An unavailable field **cannot** count as a successful deferral. `complete / answerable` counts fully correct tickets with all targets known. `all_fields_match / workflows` also requires withholding unknown fields. Check `unknown_answered` before releasing even a draft. The scorer cannot tell a deliberate abstention from a generation timeout.

`evaluate` saves the record even with missing fields and then exits 2. Scores themselves have no deployment threshold. `recount` recomputes scores from saved rows and checks the panel digest and summary. Keep trusted copies separately. It cannot authenticate edited predictions. No command retrains on the external panel.

For your own application, supply an `origami.panel/1` object. Every case needs a distinct portable ID, split and the same field names. Each field has `prompt`, `expected` and a frozen comparator's `baseline`. Use JSON `null` for a required abstention or a withheld baseline. Scoring compares stripped exact text. Include controls with opposite labels, unknown inputs and the full production mix. Group by source before splitting. The checker rejects normalized prompt reuse across the course and panel, and within the panel. Semantic independence remains your responsibility. Use a separate runtime per course for this check.

```json
{"schema":"origami.panel/1","cases":[{"id":"job17","split":"new_wording","fields":{"print":{"prompt":"Job 17. Run the press now? Await a decision.\nEnabled:","expected":null,"baseline":null},"courier":{"prompt":"Job 17. The customer will take it home.\nEnabled:","expected":"no","baseline":"no"}}}]}
```

### What happened on two small models?

In one local MLX trial per model, Qwen2.5-0.5B scored 22/24 on print and 18/24 on courier. SmolLM2-360M scored 20/24 and 23/24. Both runs spent 320 updates, paused after the first skill and resumed. Both blocked both skills. The workshop uses a zero wrong-assertion budget. The simple comparator completed 4 of 12 answerable workflows. Four additional tickets contain unknowns. These are synthetic onboarding checks. They show why the workflow reports unavailable routes separately. They do not measure general language ability. For an example with approved routes see [the settings assistant](../examples/mastery91/README.md).

## 4. Customize the course

The workshop writes the complete `origami.job/2` file. Edit a copy **before** training. The top-level fields are `schema`, `settings`, `protected` and `skills`. Protected rows need a **shared** group and two distinct answers. Each additional pair needs a fresh group. The same rule applies to teach, practice, dev and test. A group or prompt reused across splits fails validation.

```json
[{"group":"copy","prompt":"Item: 23\nCopy: 23\nItem: 40\nCopy:","answer":"40"},
 {"group":"copy","prompt":"Item: 23\nCopy: 23\nItem: 41\nCopy:","answer":"41"}]
```

Each skill has `name`, `verifier`, `depends`, `teach`, `practice`, `probe`, `dev` and `test`. In this example `print` has `depends: []` and `courier` has `depends: ["print"]`. A dependency constrains release. It does not feed the first answer into the second prompt. For mastery, use `exact` and six adjacent opposing pairs per family. Keep the order **anchor, wording, irrelevant, obsolete, select_left, select_right**. The final pair reverses the label orientation. `RelationalMasteryGate.family` handles this for you. Supply both selectors in the same content order. See [the mastery guide](MASTERY91.md) and [role semantics](RUNTIME.md#bring-application-data). An empty probe pool requires `review_budget=0`. Probe rows add `change` and `cost`, with one `base` followed by `same` or `flip` cases.

### All LearningRuntime course settings

| Key | Default | Accepted values and meaning |
|---|---|---|
| `mode` | `adaptive` | Required runtime mode |
| `seed` | 42 | Integer 0 through 4294967295 |
| `rounds`, `steps` | 3, 10 | 1–12 rounds, 1–256 updates per round |
| `batch` | 8 | Even training batch, 4–32 |
| `rank`, `depth` | 8, 4 | 1–64 and 1–16, subject to checkpoint layout |
| `lr` | 0.001 | 0.0000001–0.01 |
| `tokens`, `context` | 12, 1024 | 2–512 generated tokens, 32–2048 total. Tokens must be smaller than context |
| `stop` | `line` | `line` or `eos` |
| `weight_gb` | 6 | Integer 1–64, model weight limit |
| `seconds`, `max_updates` | 3600, 8192 | 1–86400 seconds, 0–100000 updates. Checked between operations |
| `review_budget` | 3 | 0–8192 probe cost units per skill |
| `max_norm` | 0.09 | 0–1, native update limit |
| `min_accuracy`, `min_pairs` | 0.75, 0.6 | Fractions 0–1 on development and qualification |
| `max_lost`, `max_harm` | 0, 0 | Integer counts 0–8192 |
| `max_forced_loss` | null | Null records only. A nonnegative integer enforces a forced loss ceiling |
| `harm_weight` | 2 | 0–100. Shared job setting. Runtime promotion uses the explicit count limits |

Set `history` on the runtime or CLI, outside the course settings. Choose `reset` (default), `weights`, `experience`, `both`, `foundation` or `mastery`. The last two require a mastery gate. `--mastery` alone requires every family. Specify a fraction above zero up to one to change it. For new runs the threshold uses decimal arithmetic, so 28% of 25 needs exactly seven. The chosen candidate must improve the total correct count and preserve the complete-pair count against the base and any incumbent. Preserve at least one correct protected baseline response. Keep criteria fixed when assessing new data.

## 5. Serve only after qualification

Use a private, trusted run directory. Open the bundle in a new process with its separately stored digest. Use fresh paths for every export and report.

```python
import os
from pathlib import Path
from origami import EvolveJob, LearningRuntime

model = os.environ["MODEL"]
runtime = LearningRuntime(model, directory="learning")
course = EvolveJob.from_json("course.json")
required = ["print", "courier"]
runtime.verify(course)
ready = runtime.readiness(required)
if not ready["ready"]:
    raise SystemExit(f"Review required. {ready['fields']}")

revision = ready["fields"]["courier"]["revision"]
runtime.activate("courier", None)  # disable the child before its parent
runtime.activate("courier", revision)
digest = runtime.export("serving", required=required)
with Path("trusted.sha256").open("x") as receipt:
    receipt.write(digest)  # move to a separate trusted store
check = runtime.audit_serving(course, bundle="serving", sha256=digest, required=required)
if not check["passed"]:
    raise RuntimeError(check["checks"])
with runtime.open_bundle(model, "serving", sha256=digest, required=required) as ask:
    for skill in required:
        prompt = next(s for s in course.spec["skills"] if s["name"] == skill)["test"][0]["prompt"]
        print(skill, ask(skill, [prompt]))
```

CLI equivalents include `origami runtime export --run learning --out serving --require print --require courier` and `origami runtime audit course.json --run learning --model "$MODEL" --bundle serving --sha256 "$DIGEST" --require print --require courier`. Only use approved revisions. To audit a live run without an export omit both bundle arguments. A mismatch lists one-based row numbers and exits 2. The audit checks observed behavior. Verify the bundle digest independently.

Starting in 9.1.1, runtime generation and receiver inference process each prompt individually even when callers send lists. This trades throughput for a consistent numerical shape. Training batches are unchanged. This does not promise identical outputs across devices, model revisions or software stacks. Existing 9.1.0 ledgers retain their original gate math for verification. You can inspect, audit, activate or disable those routes. Use a fresh directory for new training. Recheck old approvals before reuse, since the historical batch and today's singleton may disagree.

## 6. Guard two fields in Python

**A fixed-label receiver will pick from its labels even on a request it has never seen.** Do not assume that a valid label means the model recognized an unknown. First require a clear, current source for each field. Then check the predictions against independently recorded decisions. An authoritative register could supply the decisions directly. Here the model's job is to flag disagreements for human review.

Run this check after `evaluate`, using a fresh output path. It makes a partial deployment failure easy to distinguish from a crash. It expects the incomplete-route case.

```bash
( rc=0; origami runtime evaluate course.json --run learning --model "$MODEL" --panel external.json --out partial.json || rc=$?; test "$rc" -eq 2 && test -s partial.json && origami runtime recount external.json partial.json )
```

Save the following as `print_guard.py`. The functions work with a trusted local record and caller-provided reader. This example requires perfect external coverage and zero unsupported assertions. Choose and freeze the acceptance policy before collecting your own panel.

```python
from hashlib import sha256
import json
from pathlib import Path

FIELDS = ("print", "courier")
SCHEMA = "print-shop/1"

def check_panel(record, revisions):
    fields = record["readiness"]["fields"]
    totals = record["summary"]["active"]["totals"]
    if not (record["readiness"]["ready"] and set(fields) == set(FIELDS)
            and all(fields[k]["revision"] and fields[k]["revision"] == revisions.get(k)
                    for k in FIELDS)
            and all(record["summary"]["active"]["fields"][k]["unknown"] > 0
                    for k in FIELDS)
            and totals["unknown_answered"] == 0 and totals["unavailable"] == 0
            and totals["answerable"] > 0 and totals["complete"] == totals["answerable"]):
        raise ValueError("External application check failed")

def receipt(bundle_digest, renderer_path):
    body = dict(schema=SCHEMA, fields=FIELDS, bundle=bundle_digest,
                renderer=sha256(Path(renderer_path).read_bytes()).hexdigest())
    return sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

def draft(ask, ticket, register):
    # Both inputs have an ID, a positive revision and one current record per field.
    if not (isinstance(ticket, dict) and isinstance(register, dict)):
        return None
    for item in (ticket, register):
        if (type(item.get("revision")) is not int or item["revision"] <= 0
                or not isinstance(item.get("id"), str)
                or not item["id"].isalnum() or len(item["id"]) > 32):
            return None
    if (ticket["id"], ticket["revision"]) != (register["id"], register["revision"]):
        return None
    for k in FIELDS:
        field = ticket.get(k)
        if (not isinstance(field, dict) or field.get("confirmed") is not True
                or not isinstance(field.get("text"), str) or not field["text"].strip()
                or len(field["text"]) > 120 or not field["text"].isprintable()
                or register.get(k) not in ("yes", "no")):
            return None
    result = {}
    for k in FIELDS:
        prompt = f"Ticket {ticket['id']}. {k} order. Signed: {ticket[k]['text']}.\nEnabled:"
        value, = ask(k, [prompt])
        if value != register[k]:
            return None
        result[k] = value
    return result
```

`confirmed` is supplied by your trusted intake process. A model never sets this flag. `None` sends the whole ticket to review. Keep the renderer, input validation and schema together in the reviewed file. Bind them to the bundle before deployment. Pin any additional preprocessors and routing configuration in the same trusted release process. A checksum alone cannot establish who authorized a release.

```python
# Run in a private directory with the verified course, trusted panel and no concurrent writer.
import json
from pathlib import Path
from print_guard import FIELDS, check_panel, receipt

required = list(FIELDS)
record = json.loads(Path("answers.json").read_text())
if record["course"] != course.fingerprint:
    raise ValueError("Use this course's panel")
runtime.verify(course)
check_panel(record, runtime.report()["active"])
digest = runtime.export("release", required=required)
if not runtime.audit_serving(course, bundle="release", sha256=digest, required=required)["passed"]:
    raise ValueError("Serving changed")
print(digest, receipt(digest, "print_guard.py"))
```

Retain both printed values in a trusted store outside the bundle. Before loading your reviewed renderer, check its bytes against the trusted release. Do not execute an untrusted script to verify itself. After loading the trusted code, read the two pinned values and compare the application receipt again before opening the bundle.

```python
from print_guard import draft
if receipt(trusted_digest, "print_guard.py") != trusted_receipt:
    raise ValueError("Different application contract")
with runtime.open_bundle(model, "release", sha256=trusted_digest, required=list(FIELDS)) as ask:
    ticket = dict(id="Z17", revision=2, print=dict(confirmed=True, text="approved"),
                  courier=dict(confirmed=True, text="pickup"))
    register = dict(id="Z17", revision=2, print="yes", courier="no")
    print(draft(ask, ticket, register))
```
