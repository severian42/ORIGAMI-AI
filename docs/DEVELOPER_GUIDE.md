# The ORIGAMI developer guide

[Teach when to switch rules](RELATIONAL_POLICY.md) · Learn from a recurring match, its opposite and a column migration. Leave unrelated decisions to the original model.

[Carry a demonstrated rule to a second decision](RELATIONAL_TRANSFORM.md) · Teach a small transformation of model activations. Test both answer orders, change the rule and check when to preserve the original response.

[Discover an informative lesson](LESSON_DISCOVERY.md) · Choose an observation, confirm the rule on a different input, then prioritize distinctions your receiver misses. Experimental in 11.6.

[Teach through consequences](VERIFIED_OUTCOMES.md) · Separate plausible rules with a worked example, link action and result predictions, then check both without the example.

[Teach a model to work without hints](HARNESS.md) · Try the experimental API with local MLX or Hugging Face callbacks. Require fresh confirmation and check protected cases after reload.

[Bring your own task](TASKS.md) · Use `Evolve.task` with CSV, JSONL, dataset splits and custom model callbacks. Use `audit=True` when you have labels. If they arrive later, [freeze predictions and grade them separately](TASKS.md#blind-predictions-and-candidate-coverage). Both workflows keep evaluation answers out of practice.

Install `python -m pip install origami-local==11.6.0`. The CLI and Python API come with the package. To run the scripts below, open the [matching source archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip) and run them from its top-level directory.

[Coding Engineer](CODING_ENGINEER.md) · Use `Evolve.engineer` to reuse verified programs and distinguishing tests, check new combinations, replay earlier skills and evaluate whether consolidation pays.

[Find a test that tells two rules apart](INVESTIGATOR.md) · Run `origami investigate demo` or the [SQLite example](../examples/investigator.py) from this checkout.

**11.3** · [Learn from several wordings of one incident](INVARIANT113.md). Run `python examples/invariant113/demo.py` to exercise selection, verification, export and undo. [Check transfer](INVARIANT113_RESULTS.md) on separate incidents.

**11.2** · [Choose which corrections to check](ACTIVE112.md). Run `python examples/active112/demo.py` from this checkout. See [which answers changed](ACTIVE112_RESULTS.md) before using it with real data.

**11.1** · [Measure and repair an overcorrection](ISOLATION111.md). Run `python examples/isolation111/demo.py` from the matching source archive. Verify both earlier and newly learned answers. [See the two-model failure analysis](ISOLATION111_RESULTS.md).

**11.0** · [Learn a decision from verified experience](NEXUS11.md). Run the offline positive control, connect your local decoder, replay the journal and qualify a receiver on fresh cases. See [what transferred](NEXUS11_RESULTS.md).

**10.5** · [Check whether a change actually matters](EQUIVALENCE105.md). Try a receiver-specific comparison on saved answers first. Reuse the same application checker in your inherited training run. [Qwen3-4B results](EQUIVALENCE105_RESULTS.md).

**10.4** · Want to know which old answers a new skill might displace? [Track a fixed set of requests](TRACKING104.md), then verify the candidate on separate data. [Check the head-to-head results](TRACKING104_RESULTS.md).

**ORIGAMI 10.3** · [Checkpoint selection](#keep-the-right-checkpoint) · [One local workflow](UNIFIED.md) · [Qwen3-4B results](PROGRESSIVE.md) · [Reproduce the course](../examples/progressive/README.md)

**Bounded RSI in an application** means the developer owns the goal and the model can contribute checked corrections. Start with [the runtime](RUNTIME.md) if your product needs several skills. For a single adapter, go directly to [designing a lesson](#design-the-lesson). To inspect or steer a frozen model, [skip training](#work-without-training).

[Evolve 9.1 · Relational Mastery Verification](MASTERY91.md) adds opt-in relationship tests, replay and a matched study of whether earlier lessons help. Use [the settings assistant](../examples/mastery91/README.md) as a complete data-to-audit example.

[**Evolve 9 · Build a local learning assistant**](RUNTIME.md) · Start with a paired decision and a verifier. [Forge](../examples/forge/README.md) includes a CLI, interactive session and reproducible full study. The earlier workflows below remain available.

<details>
<summary>Earlier courses, experimental receivers and research interfaces</summary>

**[Evolve 6 · Continual jobs](EVOLVE60.md)** · Local alpha. Start with `origami job init lesson.json --continual` or `EvolveJob.continual`. Try scenario review, private adapter inheritance and per-request validation. [Measurements and limits](EVOLVE60_RESULTS.md).

**[Unified Evolve jobs · 5.0](UNIFIED50.md)** · Start with `origami.EvolveJob` or `origami job init lesson.json`. Import paired records, try frozen fixes and verified practice, resume skills and audit once. Use `job.export` and `EvolveJob.open_bundle` for explicit serving. [Transfer and interference](UNIFIED50_RESULTS.md).

[Map a dataset](UNIFIED50.md#try-your-own-data-without-a-model) · [Pick another workflow](../README.md#pick-your-starting-point) · [Job signatures](SYMBOLS.md#evolvejob-methods) · [Instructions for coding agents](../llms.txt)

**[Autonomous Observation Discovery · 4.1](OBSERVATION41.md)** · `origami.evolve.discover_observations` learns a finite program from simultaneous binary sensors. `ObservationModel.diagnose` selects experiments from an unknown, repeatable start. `audit` tests alternate paths against a trusted task. [Scope, costs and controls](OBSERVATION41_RESULTS.md).

**[Experimental system identification · 4.0](IDENTIFICATION40.md)** · `origami.evolve.identify_system` fits and checks an executable predictor for a resettable scalar interface. `SystemModel.operations()` exposes transitions, `predict()` can abstain and `ground()` tests new commands with paid observations. NumPy only. [Evidence and limitations](IDENTIFICATION40_RESULTS.md).

**[Compositional Relational Dynamics · 3.9](DYNAMICS39.md)** · `origami.evolve.discover_dynamics` identifies a small reversible program from binary outcomes. `resolve_commands` pays for new probe answers. `Evolve.bind_dynamics` learns phrase mappings with frozen MLX or PyTorch features. Always handle `answer=None`. [Measured scope](DYNAMICS39_RESULTS.md).

**[Contextual Relational Synthesis · 3.8](CONTEXT38.md)** · `Evolve.contextual_receiver` answers one binary question from a single prompt. `Evolve.crossed_receiver` requires a known exclusive assignment and four prompts per decision. Check `reader.accepted` and `reader.explain()` for fallback. Frozen model, opt-in, session-only. [Evidence and failure cases](CONTEXT38_RESULTS.md).

**[Receiver Synthesis · 3.7](SYNTHESIS37.md)** · `Evolve.synthesize_receiver` compares frozen readouts of paired questions. `selective=True` enables a per-example fallback. Supply disjoint teaching, selection, verification and protected data. Check `receiver.accepted` before attributing predictions to a new readout. No export. [Measured limits](SYNTHESIS37_RESULTS.md).

**[Adaptive Receiver Engineering · 3.6](RECEIVER36.md)** · `Evolve.engineer_receiver` compares the original behavior, changing the readout and training a reversible classifier. `ReceiverTrial.predict` tests new pairs within the same session. `ReceiverPolicy` also accepts your own scores. [Measured limits](RECEIVER36_RESULTS.md). Opt-in with no automatic promotion.

**[Adaptive Learning Strategy Discovery · 3.5](DISCOVERY.md)** · Use `Evolve.discover` for an experimental, reversible paired classification study on PyTorch or MLX. `StrategyDiscovery.run` accepts custom lazy training streams. Review [evidence and costs](DISCOVERY_RESULTS.md) before spending a training budget. This API cannot export or serve an adapter.

**[Receiver-Guided Relational Mastery · 3.4](MASTERY.md)** · `RSI.mastery` trains both directions of a verified pair. `MasteryGate` checks readiness and `RelationSpace` requests a separating observation before composing. [Experimental scope and evidence](MASTERY_RESULTS.md).

**[Intrinsic Relational Curriculum · 3.3](CURRICULUM.md)** · `RSI.curriculum` supervises hidden relationships on PyTorch and MLX. Use `relation_states` and `predict_coordinates` to probe transfer independently of the model's own answers. [Experimental evidence](CURRICULUM_RESULTS.md).

**[Adaptive relational learning · 3.2](ADAPTIVE32.md)** · Call `task.adapt` on an invariant task to compare supervised strategies with complete development answers. Use `task.verify_adaptation` for local recounts. [Evidence and limitations](ADAPTIVE32_RESULTS.md).

**[Relational invariant learning · 3.1](INVARIANT.md)** · `RSI.invariant` compiles verified binary cases across layouts. Train with PyTorch or MLX. A joint gate checks both orders of every required view. See [measurements and limits](INVARIANT_RESULTS.md) before enabling the experimental loss.

**[Recursive learning · 3.0](RECURSIVE.md)** · Use `RecursiveLearner.fit` on separate source skills, `ProbeSpace` for active model review and `learner.run` for a fresh skill with a locked recipe. This experimental path requires complementary A/B practice. The verifier and release gates stay outside the learned procedure.

**[Unified RSI · 2.6](RSI.md)** — `RSI.binary(records, instruction=..., labels=...)`, `RSI(lesson)` or `RSI.from_json(path)`. Start with `origami rsi --help`. After a blocked audit use `generate(prompts, original=True)` or close the session. A rejected branch cannot serve or export.

</details>

**Developer resources** · [API contracts](API.md) · [Exact Python signatures](SYMBOLS.md) · [Quickstart](../README.md#train-your-first-adapter) · [Coding assistant context](../llms.txt)

Already have verified corrections? [Preview what each lesson might change](PREDICTIVE_LEARNING.md) and protect a second phrasing of the same decision. For a queue of unverified cases, [review uncertain answers first](DECISION_GUIDE.md).

Start with a decision your application needs to make. What should change the answer? What should leave it alone? Who checks the result?

For a build bot, the **current** test result determines the queue. The previous result can be a distraction. For a different question, “Did the build recover?”, both results matter. Write down the question before teaching the relationship.

| Your goal | Start with | What persists |
|---|---|---|
| Pick a limited number of cases to verify each training round | [Decision guide](DECISION_GUIDE.md) | The accepted adapter and audit. The reviewer is optional at inference |
| Teach short, checkable responses with a frozen base | [Evolve](#train-from-python) | One audit report and, on a pass, a removable adapter with its routing state |
| Inspect a hidden-state change or try a reversible edit | [Portable inference](#work-without-training) | A transform only if you save it |
| Resolve a supported relation between named items | [Compiler](#compile-a-relationship) | A reusable profile, no language model required for the example |
| Change all weights or train a two-choice model | [Generative training](GENERATION.md) · [Two-choice training](LEARNING.md) | A separate training workflow with different checkpoints and gates |

**Follow one path.** For a working adapter, go through [setup](#set-up), [lesson design](#design-the-lesson), [training](#train-from-python), [audit](#read-the-audit) and [serving](#serve-or-request-review). For a frozen model, jump to [inference](#work-without-training).

## Combine a verified skill with frozen inference

Use [the integration guide](INTEGRATION.md) and [runnable example](../examples/generative/integrate.py) for short labels. Reserve separate labeled requests to fit the controller. Include near misses marked `None`, keep related variants together with `groups=`, and hold back a final panel. Choose `on_error="review"` for a service that queues requests if it cannot load both models. The controller can choose a simpler route. Inspect the trace before recommending the combined path.

When working from source, install from the repository root with `python -m pip install ".[evolve]"` instead of the versioned PyPI command below. The examples require the matching library version.

## Set up

Use a clean Python 3.11 or 3.12 environment. [Activation commands for macOS, Linux and Windows](START.md#install-and-open-the-workbench). These examples run from an empty directory with the PyPI package.

~~~sh
python -m pip install "origami-local[evolve]==5.0.0"
origami --version
origami evolve run --model smollm2-135m --download --check
~~~

The last command caches the dense SmolLM2-135M checkpoint and checks the starter lesson without training. For offline use, replace `smollm2-135m` everywhere with your local folder containing the tokenizer, config and safetensors. Omit `--download`. Python Evolve uses local files or a cached ID. A pinned Hub revision is easiest to reuse through its exact local snapshot directory.

[Apple developers can run the full Evolve workflow in MLX](APPLE.md). The PyTorch backend uses dense PyTorch causal decoders with Llama, Mistral, Qwen2 or Qwen3 layouts. Choose `auto`, `cpu`, `mps` or `cuda`. The 4 GB default guard estimates weight storage alone. Allow extra memory for activations, reference distributions and optimizer state. GGUF, adapter-only folders and remote chat endpoints cannot train here. Use `backend="mlx"` for supported MLX checkpoints.

## Choose a checker before training

Use an answer key for short labels. When two different outputs can be correct, check the behavior that matters. For example, [Git can test a proposed ignore rule](../examples/git_rules/README.md) against both files to hide and files to protect. Include a plausible wrong answer as a negative control. Keep test cases out of the practice checker.

Start with [the unified RSI workflow](RSI.md#first-run) when you want one command for practice, validation, audit and export. Use the lower-level Evolve examples below when your application owns those stages. For either path, compare with supervised training on the same lesson. Count generation attempts and verifier time alongside optimizer updates.

## Design the lesson

**For your first integration, use the bundled lesson unchanged.** Save it to inspect the exact JSON structure.

~~~sh
origami evolve init lesson.json
origami evolve run --model smollm2-135m --lesson lesson.json --check
~~~

The question below is a raw completion prompt. Evolve does not add a chat template. Put the assistant prefix in the prompt when the model expects one. Include the leading space in the training answer if the tokenizer needs it. Allow enough tokens for the stop as well.

~~~json
[
  {"prompt":"Build 41\nPrevious: PASS\nCurrent: PASS\nQueue:", "answer":" ready", "pair":"41"},
  {"prompt":"Build 41\nPrevious: PASS\nCurrent: FAIL\nQueue:", "answer":" investigate", "pair":"41"}
]
~~~

The two rows form one contrast. Give them one ID and keep them together. Use distinct IDs for different events. If real examples have no meaningful opposite, use the independent-row path. Inventing pairs changes the learning problem.

| Part of the lesson | Who can use it? | Example for a build bot |
|---|---|---|
| `discover` | The model sees prompts. The verifier may see answers. | Logs to practice on |
| `lessons` | Supervised updates and the verifier | A small set of reviewed examples |
| `calibration` | The answer filter | Separate examples of valid completions |
| `anchors` | Protection loss and routing | Existing ticket-copying pairs |
| `validation` | Keep or roll back each round | Queue labels plus named old tasks |
| `test` | One final audit of the chosen branch | Fresh builds and fresh examples of those same old tasks |
| Optional `unsupported` | Learn, calibrate and audit a refusal boundary separately | Cancelled builds, malformed events or unrelated requests |

The [build-bot example creates a complete paired lesson](BUILDS.md) from 128 rows. To import your own file, use `from_source`. For an iterable, a DataFrame converted to records or a Hugging Face Dataset, use `prepare`. You can also assemble the roles yourself to preserve official splits.

### Import your own rows

Suppose `tickets.csv` has columns `message` and `team`. Each row is a complete support request and one human-reviewed destination. Use at least 48 distinct prompts. For plain CSV or JSONL, no network access is needed.

~~~python
from origami.evolve import from_source, save_lesson, validate

tickets = from_source(
    "tickets.csv", prompt="message", answer="team",
    template="Request: {text}\nTeam:", limit=128, seed=42,
)
print(validate(tickets))
save_lesson(tickets, "tickets.json")
~~~

The importer takes the first `limit` rows and shuffles groups. It sets `min_pairs=0` for these independent labels. Keep the default `legacy` sampling for this case. With a real two-row `case_id` column, pass `pair="case_id"`, then set `tickets["settings"]["rehearsal"] = "adaptive"` before saving. Never split one pair at the limit.

For a serious trial, separate customers, issue threads and near-duplicates **before** assigning roles. The importer checks duplicate prompts and keeps pairs intact. It cannot identify every paraphrase. Reserve a second source or later time window to test transfer. Never build a retry prefix from audit answers.

### Protect your own behavior

The default anchors cover synthetic tasks. Replace them with skills you can already measure on your model. The following standalone example adds a copying check to the starter. In a real project, replace the generator with verified examples from the application.

~~~python
from origami.evolve import starter, save_lesson, validate

def ticket_pairs(start, count):
    return [
        {"prompt": f"Copy.\nTicket: 7\nID: 7\nTicket: {n}\nID:",
         "answer": f" {n}", "pair": f"copy-{i}"}
        for i in range(start, start + count)
        for n in (2 * i, 2 * i + 1)
    ]

protection = starter()
protection["anchors"].extend(ticket_pairs(100, 6))
protection["validation"]["copy_id"] = ticket_pairs(200, 8)
protection["test"]["copy_id"] = ticket_pairs(300, 16)
print(validate(protection))
save_lesson(protection, "protection.json")
~~~

The importer reserves eight supervised rows by default. Set `teaching_rows=32` in `prepare` or `from_source`, or pass `--teaching-rows 32` on the CLI. This moves records from discovery into direct instruction. Calibration, validation, audit and protected rows stay fixed for the same source, limit and seed. Check the [allocation rules](INTEGRATION.md#choose-the-teaching-budget).

Pass `protect=protection` to `prepare` or `from_source`, or use `--protect protection.json` with `origami evolve prepare`. It takes the anchors and non-target panels. Edit or remove the bundled examples that are irrelevant to your product. Keep at least one protected group. Each must have a correct base answer on validation and audit. A model that already fails everything has no demonstrated skill to preserve.

### Pick a training recipe

| Experiment | Change in `lesson["settings"]` | Question it answers |
|---|---|---|
| Supervised baseline | `candidates=0` | Are the teaching examples alone enough? |
| Independent examples | `rehearsal="legacy"` | Do verified attempts help with single answers? |
| Paired control | `rehearsal="uniform"` | Does limiting duplication suffice? |
| Keep opposites together | `rehearsal="paired"` | Do complete pairs help? |
| Prioritize weaker pairs | `rehearsal="adaptive"` | Is the model failing one side or drifting on anchors? |
| Constrain update size | `project=True` **or** `step_projection=True` | Should the bound apply before validation or after every step? |

Keep settings and workload comparable when attributing a gain. Search, projection and evaluation cost time. Record generated candidates and elapsed time alongside gradient updates. `policy` sets the old-skill loss independently. `counterfactual` is an optional extra loss. The [API table](API.md#configuration) distinguishes Python defaults from lesson presets.

## Train from Python

Save the following as `train_skill.py`. It runs as written with the cached model. You can also [download the example](../examples/generative/custom_evolve.py) with command-line arguments. This uses the same split and verification conventions as the CLI. The CLI additionally builds the standalone Workbench page.

~~~python
from pathlib import Path

from origami import Evolve, EvolveConfig
from origami.evolve import starter, validate


def exact_verifier(lesson):
    # Discovery and teaching answers only. Never consult validation or test labels.
    keys = {
        row["prompt"]: row["answer"].strip()
        for role in ("discover", "lessons")
        for row in lesson[role]
    }
    return lambda prompt, text: keys.get(prompt) == text


def train_skill(model, lesson, out, *, verify=None, device="auto", progress=None):
    validate(lesson)
    cfg = EvolveConfig(**lesson["settings"])
    dest = Path(out)
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    questions = [row["prompt"] for row in lesson["discover"]]
    ids = [row.get("pair") for row in lesson["discover"]]
    outside = lesson.get("unsupported", {})
    inputs = dict(
        questions=questions,
        discovery_pairs=ids if all(ids) else None,
        anchors=lesson["anchors"],
        lessons=lesson["lessons"],
        calibration=lesson["calibration"],
        validation=lesson["validation"],
        scaffold=lesson.get("scaffold", ""),
        unsupported=outside.get("train"),
        reject_calibration=outside.get("calibration"),
    )
    with Evolve(model, config=cfg, device=device) as session:
        session.preflight(**inputs, tests=lesson["test"], unsupported_test=outside.get("test"))
        dest.mkdir(mode=0o700, parents=True)
        checker = exact_verifier(lesson) if verify is None else verify
        session.fit(**inputs, verify=checker, progress=progress)
        report = session.audit(lesson["test"], unsupported=outside.get("test"))
        session.save_report(dest / "report.json")
        if report["accepted"]:
            session.export(dest / "skill.safetensors")
        return report

if __name__ == "__main__":
    data = starter()
    data["settings"].update(rehearsal="adaptive", step_projection=True)
    report = train_skill("smollm2-135m", data, "runs/alerts")
    print(report["accepted"], report["reasons"], report["audit"]["target"])
~~~

~~~sh
python train_skill.py
~~~

Use a fresh directory each time. Pass `json.loads(Path("tickets.json").read_text(encoding="utf-8"))` as the lesson to run your own workflow. If you prefer the CLI, use the same prepared file with `origami evolve run --lesson tickets.json --model smollm2-135m --out runs/tickets`.

### Bring a verifier

The default lookup uses just discovery and teaching labels. A custom checker can instead call a trusted parser or a local reference implementation. Here a build policy derives the correct label from one field. Run it from the same folder as `train_skill.py` and the README's `builds.json`. This is an alternative integration of the same example.

~~~python
import json
from pathlib import Path
from train_skill import train_skill

def check_build(prompt, completion):
    current = [s for s in prompt.splitlines() if s.startswith("Current: ")]
    expected = {"Current: PASS": "ready", "Current: FAIL": "investigate"}
    return len(current) == 1 and expected.get(current[0]) == completion

def observe(event):
    if event["stage"] == "validation":
        print(event["round"], event["promoted"], event["reasons"])

builds = json.loads(Path("builds.json").read_text(encoding="utf-8"))
report = train_skill("smollm2-135m", builds, "runs/builds",
                     verify=check_build, progress=observe)
print(report["accepted"], report["reasons"])
~~~

Return a Python `bool`. The verifier checks **teaching answers too**. It may see repeated attempts. Keep it deterministic and side-effect free. Never execute generated code in the trainer. A verifier accepting multiple equivalent answers affects practice only. Built-in validation and audit still compare stripped text to the specified answer. Use canonical output formats or an additional independent evaluator for richer tasks.

## Read the audit

This works with only the base install. Set `run` to a completed CLI or Python run. A structurally valid report can describe a **rejection**.

~~~python
import json
from pathlib import Path
from origami.evolve import validate_report

run = Path("runs/alerts")
result = json.loads((run / "report.json").read_text(encoding="utf-8"))
config = validate_report(result)
print("Export", result["accepted"], result["reasons"])
for name, scores in result["audit"].items():
    print(name, scores["initial"], "->", scores["correct"], "lost", scores["lost"])
    if "forced" in result:
        print("Always on would lose", result["forced"][name]["lost"])
for step in result["rounds"]:
    exposure = step.get("training", {}).get("rehearsal", {})
    print(step["round"], step["promoted"], exposure.get("archive_rows"))
~~~

- `correct` counts all right answers. `both` requires both members of a pair. `lost` counts previously right answers now wrong, even if other answers improved.
- `archive_rows=0` means no discovered examples entered that round's training batches. A gain may come entirely from teaching examples.
- If `forced` loses old answers while `audit` preserves them, routing is protecting the application. Merging the adapter into all requests would discard that protection.
- Keep the old deployment if the audit fails. Diagnose on validation, freeze the next recipe, then use fresh audit examples. Changing the threshold after seeing test outcomes invalidates that test.

For individual errors, add `--predictions` to a CLI run. In Python, use `records=True` on the **original** audit call and then `session.save_predictions(path)` before closing. Keep the JSONL private. Open the CLI run's `index.html` locally and import its matching file. [Review and replay](REVIEW.md)

## Keep the right checkpoint

**Start with a failure you can recognize.** An assistant that gets 36 of 40 calendar requests right before and after training might still have broken an important lookup. On [the 10.3 panel](WINDOWS103_RESULTS.md) the replacement answer would have requested a write. Test read versus edit as an opposing pair. Compare each previously correct answer on new, independent requests before changing which model serves your users. Do not execute a predicted action as part of verification.

<picture>
  <source media="(max-width: 620px)" srcset="art/calendar-swap-mobile.svg">
  <img src="art/calendar-swap.svg" width="100%" alt="A fixed cancellation and a newly broken appointment lookup cancelled each other in the average.">
</picture>

Once you have a [verified shared adapter](ADAPTIVE_CONSOLIDATION.md), you can add a skill in three ways. Keep verified repeated answers in a [fast memory](HOMEOSTASIS102.md), train one shared adapter, or let development data decide with `strategy="auto"`. For training, pass `windows=ConsolidationWindows()` to evaluate an intermediate checkpoint within each epoch.

~~~python
from origami.unified import ConsolidationWindows

def review_lesson(run, parent, panels, review_file):
    result = run.homeostasis(
        **panels,
        parent=parent,
        strategy="auto",
        windows=ConsolidationWindows(),
    )
    result.write_report(review_file)
    print("Serving recommendation", result.action)
    print("Candidate step", result.selected_step)
    for epoch in result.window_history():
        print(epoch["step"], epoch["reason"], epoch["lost"])
    return result
~~~

Supply a verified `(directory, manifest_digest)` parent and [fresh panels](HOMEOSTASIS102.md#what-goes-in-panels). Include old and new skills. Use the same checker version as the parent. For a single adapter without fast memory, use `run.consolidate` with the same arguments except `strategy`.

| Decision | Inspect | Serve |
| --- | --- | --- |
| `consolidate` | `result.passed` and the independent application test | `save_verified` then `model.open_shared` |
| `memory` | `result.memory_passed` and examples that must fall back | `save_engram` then `model.open_engram` with the exact parent |
| `preserve` | Reasons for rejection or skipped training | Keep the current version |

Store the digest separately from each private artifact. A successful candidate still needs a test against your own scenarios. A memory gate cannot certify how a different adapter will behave. [Complete example with export and reload](HOMEOSTASIS102.md#add-a-lesson-to-your-application) · [Understanding checkpoint signals](WINDOWS103.md#how-the-selection-works).

## Serve or request review

A passing run produces two bound files. Keep the model snapshot, adapter and report together. The loader checks consistency. Only accept artifacts from sources you trust. Run this after the Python example. A missing or rejected skill leaves the existing application path in charge.

~~~python
import json
from pathlib import Path
from origami.evolve import load_verified, validate_report

def respond(model, run, prompts):
    path = Path(run) / "report.json"
    fold = path.with_name("skill.safetensors")
    if not path.is_file():
        return ["review"] * len(prompts)
    report = json.loads(path.read_text(encoding="utf-8"))
    cfg = validate_report(report)
    if not report["accepted"] or not fold.is_file():
        return ["review"] * len(prompts)
    with load_verified(model, fold, path) as skill:
        if cfg.selective:
            return [r["answer"] if r["action"] == "answer" else "review"
                    for r in skill.decide(prompts)]
        active = skill.route(prompts)
        answers = skill.generate(prompts)
        return [a if on and a else "review" for on, a in zip(active, answers, strict=True)]

print(respond("smollm2-135m", "runs/alerts", ["Alert 92 on mail.\nSeverity: HIGH\nAction:"]))
~~~

This example chooses human review on bypass. Ordinary scoped `generate` can instead return the original answer. `None` can also mean generation exhausted its stop budget. In a service, load once per worker at startup, serialize use of the session, reject mismatches, and keep a known-good fallback. Validate output against the application's schema before acting on it. A learned route can misclassify an unfamiliar prompt.

**Want the model to decline similar-looking requests?** The review preset adds separate unsupported examples. It uses `candidates=0`, so this example is supervised. Open the generated JSON to see the three negative panels.

~~~sh
origami evolve init --review --counterfactual 0.5 review.json
origami evolve run --model smollm2-135m --lesson review.json --out runs/review
~~~

After a pass, call `respond` with `"runs/review"` and a prompt such as `"Alert 981 on mail.\nPrevious severity: HIGH\nSeverity: UNKNOWN\nAction:"`. For the decision reason, use `skill.decide(prompts)` inside the session. Keep deterministic constraints outside the model.

## Work without training

### Read a batch of hidden states

A visitor asks for a way to film with both hands free. Your inventory calls that a tripod. You can compare representations of these texts without generating an answer.

Use the model from [setup](#set-up), or substitute a dense local folder. `session.layers` gives the measured block numbers immediately. Pick from that tuple each time you change models.

~~~python
from origami import from_pretrained

texts = [
    "I need both hands free while filming myself.",
    "A tripod holds a camera steady.",
    "A yarn winder makes balls of yarn.",
]
with from_pretrained("smollm2-135m", backend="hf", device="cpu") as session:
    print(session.layers, session.width)
    depth = session.layers[0]
    vectors = session.states(texts, layer=depth, pooled=True)
    print(vectors.shape)
    assert vectors.shape == (len(texts), session.width)
~~~

For SmolLM2-135M, expect `(7, 15, 22) 576` and `(3, 576)`. Row 0 is the request, row 1 the tripod and row 2 the yarn winder. Asking for layer 8 on this model raises `ValueError`. Other models expose different depths.

- `session.states(texts)` selects the middle measured block and the final token of each text. This is useful for studying what the model sees immediately before a completion.
- `pooled=True` normalizes each token vector and then averages the vectors for each text. The resulting mean may have length below one. Normalize it again for cosine similarity. Compare query and catalog vectors using the same model, depth and pooling.
- The rows follow input order, including repeated strings. A batch here groups requests in one API call. The session still reads each distinct text. Keep the returned arrays if you want to reuse them.

[Run Shelf Finder](../examples/shelf_finder/README.md) to see how to choose a layer on development requests, combine vector and text scores and route weak matches to staff. The example uses frozen representations and a small search policy. No model weights change.

### Try a reversible edit

**Frozen inference.** Try a reversible edit using the model you already cached. The Evolve install includes the needed PyTorch backend. For inference alone, install `origami-local[hf]`. On Apple Silicon, install `origami-local[apple]` in a separate environment and use `backend="mlx"` with a supported checkpoint.

~~~python
from origami import from_pretrained

with from_pretrained("smollm2-135m", backend="hf") as session:
    direction = session.learn([
        ("The lamp is red.", "The lamp is blue."),
        ("The bench is red.", "The bench is blue."),
    ])
    prompt = "The color of the red bicycle is"
    probe = session.audit(prompt, direction, strength=0.25)
    print(probe["baseline"], probe["intervention"], probe["restored"])
    print(session.generate(prompt, max_new_tokens=4))
    print(session.generate(prompt, relation=direction, strength=0.25, max_new_tokens=4))
~~~

The first two fields are top next tokens. In our SmolLM2-135M check both were “red” and restoration passed. An edit can leave the winning token unchanged. `restored` compares unedited logits before and after the probe. Neither a changed token nor a successful restoration proves the edit helped. Before applying it broadly, check [separate targets and protected prompts](CALIBRATION.md) and [receiver sensitivity](SENSITIVITY.md).

### Compile a relationship

The base install can follow some changes of ownership without loading model weights. Here the people and choices stay fixed while the event changes.

~~~python
from origami import Compiler

reader = Compiler.load()
for event in ["traded belongings", "stayed put", "glorpified belongings"]:
    text = f"June has the key. Miles has the coin. Miles and June {event}. What does June hold now?"
    decision = reader.answer(text, ["key", "coin"])
    print(decision["route"], decision["answer"])
~~~

Expect `compiled coin`, `compiled key` and `abstain None`. The bundled profile supports constrained wording. Preserve abstentions. See [the Compiler API](API.md#compiler) to fit a separate profile.

## When something goes wrong

| Symptom | Check next |
|---|---|
| Import fails or the CLI reports an older version | Run `python -m pip show origami-local` and `origami --version` in the same environment. |
| Duplicate prompt, pair error or token overflow | Inspect all roles and the scaffold. Keep two different answers per pair, include the stop budget and rerun `--check`. |
| No correct baseline for a protected task | Measure that task on the original model, including its answer format. Use a meaningful test of a skill it actually has. |
| No validation gain or protected regression | Inspect per-round scores, compare supervised-only practice on validation and check the protection set. Keep failed audits. |
| Review or empty output | Inspect `decide` on selective models and verify the stop rule and output length. |
| Fold mismatch or blocked export | Use the exact base and untouched files from one passing run. Never edit an audit to make it load. |

[API contracts](API.md) · [Signature index](SYMBOLS.md) · [More task examples](USE_CASES.md) · [Engine status and limits](ENGINES.md)

## Relational Signal Preservation

[Train and audit swapped-choice pairs](SIGNAL_PRESERVATION.md) with `EvolveConfig(interference=0.4, counterfactual=0.4, candidates=0, rehearsal="paired")`. Experimental on PyTorch and MLX. The penalty targets unequal margins. Test transfer on unseen formats before export.
