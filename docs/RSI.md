# Bounded RSI for your own task

Use `origami.RSI` to run a single lesson with a verified training loop and a final export decision. For a multi-skill application, use [LearningRuntime](RUNTIME.md). Both support **bounded recursive self-improvement** within a budget you define.

<details>
<summary>Related research interfaces and earlier Evolve jobs</summary>

**[Unified Evolve jobs · 5.0](UNIFIED50.md)** · Start with `origami.EvolveJob` or `origami job init lesson.json`. Import paired records, try frozen fixes and verified practice, resume skills and audit once. Use `job.export` and `EvolveJob.open_bundle` for explicit serving. [Transfer and interference](UNIFIED50_RESULTS.md).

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

</details>

Suppose a model reads an export log and ships a broken file because yesterday’s job succeeded. You know which run counts. Give ORIGAMI that rule as checked examples, set a budget and name what the model must still get right. It tries corrections, trains a small adapter, retests the change and keeps the base model available throughout.

**Pick your input.** Use `RSI.binary` for any two actions with a known answer key. Use `RSI(lesson)` for an existing [Evolve lesson](LESSONS.md) with short free responses. Both return the same decision and use the same trainer. The paired review and layout checks specifically need complementary A/B decisions. A domain still needs a trustworthy source of correct answers.

## First run

Use the [installation guide](../README.md) with the `apple` extra for Apple MLX or `evolve` for PyTorch. Point `MODEL` at a local checkpoint. The first two commands need only the base install.

```sh
origami rsi init task.json --wrap omni
origami rsi inspect task.json
origami rsi run task.json --model "$MODEL" --backend mlx --check --out preflight
origami rsi run task.json --model "$MODEL" --backend mlx --baseline --out baseline
```

Read `baseline/decision.json`. Continue only if the status is `ready` and the protected skill scores make sense for your application.

```sh
status=0
origami rsi run task.json --model "$MODEL" --backend mlx --mode search --records --out experiment || status=$?
if [ -f experiment/decision.json ]; then
  origami rsi verify task.json experiment
else
  echo "Training did not produce a decision (exit $status)"
fi
```

Use `omni` only for LFM3-Omni. For a plain completion model omit `--wrap omni` and choose `--backend hf` for PyTorch. Python also accepts a callable `wrap` that applies your model's chat template including the assistant prefix. Check the exact prompt on your tokenizer. `inspect` and `task.inspect()` show prompt counts, test groups and action coverage. Check warnings for one-sided panels and synthetic protection. `--check` adds model and split checks. Planning can compute gradients even during checks, with zero optimizer steps.

The sample is deliberately easy. **Blocked** is a valid result, including when the base model already gets everything right. CLI exit 2 can mean blocked, abstained or an error. Check for a new `decision.json` and read its status. Always use a fresh output directory.

## Is the model ready?

`--baseline` runs the frozen model only on validation prompts. `ready` means each protected skill has at least one correct answer. Look at the denominators before interpreting preservation. `missing_baseline` returns exit 2. Check the chat wrapper and stop tokens, then rerun in a new directory. Add `--samples 3` to save up to three private misses, protected skills first. This is separate from `--check` and never scores the test set. Call `task.run(model, out="baseline", baseline=True, samples=3)` in Python. Errors during model opening, preflight, fitting or audit leave `failure.json` with a stage and error type when the directory is writable. Invalid arguments can fail before reservation.

For a complete free-response example with executable supervision, see [Git as an independent verifier](../examples/git_rules/README.md).

## Replace the sample

Edit the JSON from `init`, or build the task in Python. This complete example reads the generated JSON.

```python
import json, os
from pathlib import Path
from origami import RSI

spec = json.loads(Path("task.json").read_text())
task = RSI.binary(**spec)
result = task.run(os.environ["MODEL"], backend="mlx", mode="output",
                  budget=2, out="review", records=True,
                  settings={"steps": 12, "rounds": 2})
print(result["status"], result.get("groups"), result.get("actions"))
if result["report"]:
    print(result["report"]["reasons"])
```

One record looks like this. The answer must match a name in `labels`, here `["Deliver", "Retry"]`.

```json
{"id":"j09b","group":"batch09","split":"practice","text":"Run 12 succeeded. Latest export 13 failed.","answer":"Retry"}
```

| Split | Purpose | Sample size in cases |
|---|---|---:|
| teach | Initial supervised examples | 4 |
| practice | Search or review pool | 8 |
| calibration | Screen candidate responses, separate from learning | 6 |
| reference | Estimate a plan's effects, needed for planning only | 4 |
| validation | Decide which rounds survive | 4 |
| test | Final audit, never use this for tuning | 6 |

Use distinct IDs and texts. Keep every version of one event in one split with the same `group`. Without a group the case ID defines the unit. Each case becomes two prompts with choices reversed. Put opposing facts in separate cases under one group to measure whether a whole situation was handled correctly. A correct swap alone cannot establish understanding.

Default `layouts=("last","first","bracket")` uses the first layout for teaching, review and primary scoring. The others test whether moving or reformatting the choices breaks the answer. You can supply a deterministic `render(text, instruction, ordered_labels, layout) -> str` in Python. Render the labels in the supplied order. Keep the answer key, case ID and split out of the prompt. Alternate development layouts can veto promotion. Test layouts are scored only during the final audit. Fix these choices on development data before opening a fresh test.

**Replace the copy exercise.** The built-in protected skill only checks copying numbers. Pass `protection={"anchors": rows, "validation": {"routing": dev}, "test": {"routing": held}}` for real skills. Each list contains already wrapped `{"prompt": ..., "answer": ..., "pair": ...}` rows. Use at least 12 anchor prompts in pairs and independent validation and test cases for each skill. Use answers the model can finish within `tokens`. Check how many protected answers the frozen model got right.

Here is a second protected skill for the example above. It checks destination extraction. Use your model's wrapper on these prompts too. Generate prompts from your actual workload before relying on retention.

```python
from origami.evolve import omni_prompt

wrap = omni_prompt if spec.get("wrap") == "omni" else str

def destinations(start, count):
    return [
        {"prompt": wrap(f"Order {i} departs Paris for {city}. Return only the destination city."),
         "answer": city, "pair": f"route{i}"}
        for i in range(start, start + count) for city in ("Oslo", "Rome")
    ]

protection = dict(anchors=destinations(1, 6),
                  validation={"destination": destinations(11, 4)},
                  test={"destination": destinations(21, 6)})
protected_task = RSI.binary(**spec, protection=protection)
```

For Omni, `repr(protection["anchors"][0]["prompt"][-15:])` should end in `<think></think>` with no trailing whitespace. The default six output tokens include the stop token. Use the same template and stop convention for every skill.

If the model cannot answer even one old prompt correctly, training or export can be refused. Inspect the prompt format, stop token and frozen responses before interpreting that as forgetting.

## Choose how corrections are found

| Mode | Input and behavior |
|---|---|
| `supervised` | Seed lessons only. Compare with this before crediting recursive search. |
| `search` | Retry practice prompts and teach verified outputs. Default. |
| `output` | Prioritize malformed generations and inconsistent choices, then uncertainty. |
| `uncertainty`, `inconsistency`, `random` | Other live review policies using the same review budget. |
| `opposition` | Supply `d1=local_path` for the binary task or `scores=...` for the [decision guide](DECISION_GUIDE.md). |
| `forecast`, `alignment`, `planned_random`, `planned_uncertainty` | Plan a fixed order with separate verified references. Start with `--mode forecast --preview`. |

The default verifier checks the practice and teaching keys. A live guide reads the first ordering's label per selected pair. In Python supply `verify(prompt, answer) -> bool` and optionally `review(pair_id) -> "A" | "B" | None` for independent checks. Never count a model agreeing with itself as external verification. `budget` limits pair reviews per round. Set `steps` and `rounds` separately. Equal steps do not imply equal cost. Compare `work`, elapsed time and any external review costs.

The planner simulates a local update, then removes each reference pair in turn from the score for that fixed plan. It abstains if any reference has predicted harm or the net score fails to stay positive. This measures sensitivity. It cannot predict an acceptance probability. For research comparisons Python allows `require_stable=False` in planning modes. All validation and final gates still apply. `validation_check` on planned binary runs measures the retained adapter's actual change in paired validation loss, including rollback.

## Read the decision

**A round promotion and a release are different decisions.** A promotion lets the next round practice with that update. Only a passing final audit allows export. [The Git example](../examples/git_rules/README.md#how-to-read-the-results) promoted all four rounds on one seed and still refused the final adapter.

| Status | What to do |
|---|---|
| `checked` or `preview` | Review compatibility or the forecast. No update was applied. |
| `ready` or `missing_baseline` | Inspect frozen validation scores. Fix prompts or stop tokens if a protected skill has no correct answers. |
| `abstained` | The requested planning check stopped training. Review the forecast. |
| `blocked` | Inspect `reasons` and keep the original model. The audited candidate is unavailable for serving. |
| `accepted` | Review the audit, then load the matching adapter and base model. |

- `decision.json` records the mode, work, timing and decision. `groups` requires every primary answer in a group to succeed. `actions` counts primary prompts per semantic answer across both orderings. With strict protection, `actions_by_layout` breaks these counts down by wording and `all_layout_groups` requires every answer across all layouts. `layout_changes` counts letter flips for identical cases and choice order, excluding unreadable outputs from the denominator. If moving the choices flips which action succeeds, a single average can hide the failure. These summarize the audited branch, including blocked branches.
- `report.json` records completed audits. Check `rounds` for rollbacks and review diagnostics. A positive A/B margin can still produce another token or fail to stop. Compare conditional errors with `wrong_first` and `wrong_stopped` on reviewed pairs.
- `--records` writes private `predictions.jsonl`, including the group and layout for binary test records. Primary rows carry text and stopped answers. Alternate rows carry token IDs, margins, routing and, with the strict guard, stopped answers. Keep it local. Treat identifiers and model outputs as sensitive.
- Only `accepted` writes `skill.safetensors`. A refusal keeps the original model. With low-level Evolve, call `engine.generate(prompts, original=True)` after rejection. Ordinary generation and adapter export are refused.

With alternate layouts `RSI` defaults to `transfer_guard="stopped"`. This retains the conditional pair veto and protects each previously correct first token and completed answer. `first` omits the stop check. `margin` uses the historical conditional gate. Binary tasks also protect previously correct primary answers. These checks cover observed examples only. Report validation checks arithmetic and consistency. Reproduction requires the original inputs, weights, settings and private trace.

## Reproduce a decision

`origami rsi verify task.json experiment` or `task.verify_run("experiment")` needs a completed run with `--records`. Verification checks the task fingerprint, report constraints, trace digest, primary and protected counts, alternate outcome patterns, grouped scores and export presence. A successful recount of a blocked run still means the adapter was refused. This local consistency check cannot authenticate the author, prove labels correct or rerun model inference.

### What actually happened?

Compare `decision.learning.rounds` with `decision.work` and `seconds`. Each round records search attempts, greedy successes, recoveries, reviewed and confirmed pairs, archive size, total archive draws, distinct examples actually drawn, retained validation gains and losses against the original, and promotion. A growing archive can coexist with zero replay or repeated rollback. Planning gradients, optimizer updates and processed positions measure different work. Elapsed time includes model setup and training through the export decision, excluding final receipt writes. External evaluation needs its own budget.

For a binary task, `task.layout("bracket")` returns a copy of that layout's test prompts and labels. Keep it sealed until scoring. `outputs` remaps A/B through each choice ordering. A constant semantic action can look balanced in letters. Invalid answers and constant letters are counted separately. These are warnings, not new promotion criteria.

On alternate layouts `exact.first` and the private `*_scored_token` measure a separate first-position scoring pass. `first` and `stopped` also record `*_emitted_token` and `*_stopped` from actual generation and veto losses of previously correct emitted tokens. `margin` keeps the inexpensive score-only path. `score_batch` and `*_decode` are [batch size, input width, logits dtype] before each argmax, not the weight precision. `emission.mismatches` and `near_ties` count both forwards across original and candidate (absolute conditional margin at most 0.1 for the latter). A near tie is a reason to inspect the run, not proof of a batch effect. Pre-2.6 `*_token` was the scored ID.

`manifest.json` binds canonical decision and report data and any exported adapter bytes. The report covers the trace digest and identity. Recount checks the model fingerprint recorded by the backend, package version and budget for consistency with the receipt, not against a reloaded checkpoint. Previous receipts are labeled `legacy_unbound`. These hashes detect inconsistency, not coordinated replacement, forged model identities, incorrect wall times or a faulty verifier.

To serve a passing adapter, load the exact original checkpoint with its report and exported skill. Replace the example prompt with the same form your application will send.

```python
from origami.evolve import load_verified

if result["accepted"]:
    with load_verified(os.environ["MODEL"], "review/skill.safetensors",
                       "review/report.json", max_weight_gb=8) as session:
        print(session.generate([task.lesson()["test"]["target"][0]["prompt"]]))
```

For other pipelines use `RSI.from_json(path)` with a normal lesson, or a JSON object with `lesson` and optional `development`, `transfer`, `references` and `groups`. Set `settings` in `run` for [Evolve options](API.md). Keep the same package and checkpoint pinned when comparing runs.
