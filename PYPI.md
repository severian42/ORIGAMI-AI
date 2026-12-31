# ORIGAMI Evolve · Bounded RSI for local LLMs

**Teach a local model a skill, see exactly what it forgot, and choose when to use it.** ORIGAMI works with local PyTorch and Apple MLX models. It can train a removable LoRA adapter or learn a small reader of the frozen model's hidden states.

**Bounded recursive self-improvement** means the model can learn from its own verified attempts. An accepted correction can enter the next training batch. A retained update starts the next round. You supply the task, a trusted way to check answers, a budget and examples of what must keep working.

## New in 11.6 · Teach when a rule applies

```bash
python -m pip install origami-local==11.6.0
origami investigate demo
```

A supplier swaps two columns in a report. Should the model match the original position, follow the field that moved, or leave the decision alone?

[RelationalPolicy](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/RELATIONAL_POLICY.md) learns from verified answers across controlled changes. It can apply, reverse, combine or suppress a bounded edit inside a frozen model. Your application supplies the model states and candidate relationships. Use the [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip) and run `python examples/relational_policy.py` for a complete offline example with artificial vectors.

You can also [compare model-written strategies](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/HARNESS.md), [discover an informative lesson](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/LESSON_DISCOVERY.md) and [check the consequences](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/VERIFIED_OUTCOMES.md) with an independent verifier. The new APIs are experimental. Test protected behavior before using an edit. Both models in our study lost some previously correct answers.

## Check predictions when the answers arrive

Your local model suggests two warehouses for a shipment. What if the correct one was missing from both guesses? [Evolve.task](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/TASKS.md#blind-predictions-and-candidate-coverage) can check alternatives from a catalog you supply, then choose a measurement that distinguishes them within your budget.

Use `task.propose()` to freeze predictions before the manifest arrives. Use `task.grade()` later to see which answers were missing, selected incorrectly or left unresolved. Use `task.ranked()` to account for one model response that produces several candidates. Try the [offline parcel demo](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/examples/blind_tasks.py).

**Upgrading from 11.4?** Version 11.5.0 snapshots list-valued predictions and observations before callbacks can overwrite them. [Recheck affected runs](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/TASKS.md#input-isolation) before using them for training.

Two suppliers both write `07/05`. Is that July 5 or May 7? Reuse the question that settled it last time. How did **this** supplier write a known February date? Evolve can ask again and independently check the result against a ledger.

[Task sessions](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/TASKS.md) accept CSV, JSONL, dataset splits and Python iterators. Use `Evolve.task` to score an existing model, investigate competing answers or prepare verified practice for `EvolveJob`. Keep evaluation results out of reusable memory with `audit=True`.

[Offline walkthrough](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/examples/verified_tasks.py) · [Local MLX and PyTorch example](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/examples/model_tasks.py) · [Example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip)

## Find the test that changes the answer

Two programs total groups of three. Both pass every full batch. What happens to a short final batch? [Investigator](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/INVESTIGATOR.md) looks for an input where the proposed rules disagree. Your application checks the answer against a trusted source.

[Coding Engineer](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/CODING_ENGINEER.md) keeps verified helpers and distinguishing tests in a local SQLite session. Reuse a test on a new problem, verify a new combination and replay previous skills. The [offline example](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/examples/coding_engineer.py) uses reviewed functions. For model-generated code, supply your own isolated execution environment and independent verifier.

[NEXUS](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/NEXUS11.md) learns small corrections to yes/no decisions from verified examples. [Check new wording](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/INVARIANT113.md) and protect old decisions before exporting. [See the study limits](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/INVARIANT113_RESULTS.md). Previous journals without a complete exposure history can be inspected but cannot qualify a new export.

## Keep a good checkpoint before it disappears

A model can learn a new command midway through training and forget it a few updates later. Evolve can save a promising state, continue training and audit the strongest candidate before you deploy it. Evolve also includes two ways to add a skill to a shared adapter.

- **Fast memory** can use repeated, verified answers without any optimizer steps.
- **Relational rehearsal** can move a skill into a single adapter that runs without the memory table.

In a seven-task Qwen3-4B study, automatic memory corrected 24 of 31 mistakes. Relational rehearsal corrected 26. Each kept all 189 previously correct old-skill answers. These are separate paths on one controlled panel. The strict controller rejected every training segment. [Full 10.2 report](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/HOMEOSTASIS102_RESULTS.md).

**What the new selector found.** One Qwen3-4B checkpoint raised reminder accuracy from 4/40 to 33/40 on new requests. It passed the internal checks and still broke one previously correct calendar request. Lowest training loss found the same checkpoint. Neither method demonstrated reliable improvement without forgetting. Adaptive windows are opt-in.

[Use the new checkpoint API](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/WINDOWS103.md) · [See the separate 10.3 comparison](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/WINDOWS103_RESULTS.md)

## One model, several skills

Start with `from origami.api import Model`. Bind a local directory with `model = Model.load(path)`. Try `course, panel = model.workshop()`, check `model.inspect(course)`, then call `run = model.evolve(course)`. Review `run.report()["readiness"]` and write an offline report with `run.workbench.write("learning.html")`. The learning path requires a supported local checkpoint and the apple or hf extra.

[Unified API](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/UNIFIED.md) · [Qwen3-4B experiment](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/PROGRESSIVE.md)

## See a skill pass and another get blocked

```bash
python -m pip install -U origami-local
origami evolve demo
origami ui
```

Open **Training → Evolve**. These are recorded runs. You can inspect them without model weights or an API key.

In the incident exercise, SmolLM2-135M answered all 128 synthetic alerts correctly. Switching the adapter on only for matching requests preserved all 130 previously correct answers. Leaving it on broke three. In the inventory exercise, the candidate missed the requirements and Evolve blocked export. [Inspect the experiments](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/EVOLVE.md#what-happened).

## New in 9.1 · Relational Mastery Verification

Does a model still follow the current request when an obsolete instruction is written last? Use `origami runtime init mastery.json --mastery` to create a two-skill example. A complete family requires twelve correct decisions. Evolve also replays earlier skills before recording each new lesson. [Run the mastery course](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/MASTERY91.md) · [Read the two-model study](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/MASTERY91_RESULTS.md).

## Run your own course

Install `origami-local[apple]` for Apple Silicon or `origami-local[hf]` for PyTorch and Transformers. Set `MODEL` to a supported local checkpoint and work in a new private directory.

```bash
origami runtime init course.json
origami runtime inspect course.json --model "$MODEL"
origami runtime train course.json --model "$MODEL" --run ./learning
origami runtime status --run ./learning
origami runtime verify course.json --run ./learning
origami runtime recheck course.json --model "$MODEL" --run ./learning
origami runtime dashboard --run ./learning --out review.html
```

Start with the example, then replace its scenarios. Pair requests that should give opposite answers. Add cases that should stay the same when wording changes. Keep fresh questions outside training to check generalization. If training exits with code 2 and `active` is empty, no skill qualified. Open `review.html` to find out why. `verify` checks the saved decisions. `recheck` runs the approved skills again. An empty replay means no active answers were tested.

The base checkpoint stays frozen. Your app can select a saved skill, switch back to an earlier version or use the base. Chat does not train the model. Improvements are task-specific. Faster learning across successive skills remains an open research question.

[Runtime guide](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/RUNTIME.md) · [Git assistant](https://github.com/severian42/ORIGAMI-AI/tree/v11.6.0/examples/forge) · [Developer guide](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/DEVELOPER_GUIDE.md) · [Source and examples](https://github.com/severian42/ORIGAMI-AI)

### Will the whole application work?

Run `origami runtime workshop shop` for a complete two-skill course and separate test panel. [Walk through training, required routes, gate explanations and cold replay](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/docs/READINESS.md). A successful verification can reproduce a rejection.
