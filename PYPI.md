# ORIGAMI Evolve · Bounded RSI for local LLMs

**Teach a local model a skill, see exactly what it forgot, and choose when to use it.** ORIGAMI works with local PyTorch and Apple MLX models. It can train a removable LoRA adapter or learn a small reader of the frozen model's hidden states.

**Bounded recursive self-improvement** means the model can learn from its own verified attempts. An accepted correction can enter the next training batch. A retained update starts the next round. You supply the task, a trusted way to check answers, a budget and examples of what must keep working.

## One model, several skills

Start with `from origami.api import Model`. Bind a local directory with `model = Model.load(path)`. Try `course, panel = model.workshop()`, check `model.inspect(course)`, then call `run = model.evolve(course)`. Review `run.report()["readiness"]` and write an offline report with `run.workbench.write("learning.html")`. The learning path requires a supported local checkpoint and the apple or hf extra.

[Unified API](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/UNIFIED.md) · [Qwen3-4B experiment](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/PROGRESSIVE.md)

## See a skill pass and another get blocked

```bash
python -m pip install -U origami-local
origami evolve demo
origami ui
```

Open **Training → Evolve**. These are recorded runs. You can inspect them without model weights or an API key.

In the incident exercise, SmolLM2-135M answered all 128 synthetic alerts correctly. Switching the adapter on only for matching requests preserved all 130 previously correct answers. Leaving it on broke three. In the inventory exercise, the candidate missed the requirements and Evolve blocked export. [Inspect the experiments](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/EVOLVE.md#what-happened).

## New in 9.1 · Relational Mastery Verification

Does a model still follow the current request when an obsolete instruction is written last? Use `origami runtime init mastery.json --mastery` to create a two-skill example. A complete family requires twelve correct decisions. Evolve also replays earlier skills before recording each new lesson. [Run the mastery course](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/MASTERY91.md) · [Read the two-model study](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/MASTERY91_RESULTS.md).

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

[Runtime guide](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/RUNTIME.md) · [Git assistant](https://github.com/severian42/ORIGAMI-AI/tree/v10.0.0/examples/forge) · [Developer guide](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/DEVELOPER_GUIDE.md) · [Source and examples](https://github.com/severian42/ORIGAMI-AI)

### Will the whole application work?

Run `origami runtime workshop shop` for a complete two-skill course and separate test panel. [Walk through training, required routes, gate explanations and cold replay](https://github.com/severian42/ORIGAMI-AI/blob/v10.0.0/docs/READINESS.md). A successful verification can reproduce a rejection.
