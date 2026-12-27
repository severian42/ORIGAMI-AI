<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI • Recursive Self Improvement for LLMs and machine learning • PyTorch and MLX">
</picture>

# Recursive self-improvement for local LLMs

**Give your model a job, a way to check its work, and a list of things it must keep getting right.** ORIGAMI Evolve turns verified corrections into small, removable skills. It records what helped, what broke and which updates earned a place in the next session.

Imagine asking for a Git rule to include a file in an archive. Then change *include* to *exclude*. A model that repeats the same answer can sound convincing twice. We teach and test those requests together. A new skill must also survive a separate qualification round before your app can use it.

[Start here](#pick-your-starting-point) · [Build your own course](docs/RUNTIME.md) · [Run Forge](examples/forge/README.md) · [Study results](docs/RUNTIME_RESULTS.md) · [API](docs/API.md) · [Cookbook](COOKBOOK.md)

## Pick your starting point

**Install [ORIGAMI 9.0 on PyPI](https://pypi.org/project/origami-local/9.0.0/).** The library and CLI install with pip. Cross-skill transfer is experimental and off by default. Python 3.12 is the tested starting point. The NumPy install can replay records without a GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U origami-local
origami evolve demo
origami runtime --help
origami runtime init course.json
```

| I want to… | Start with |
|---|---|
| Teach a local model its first skill | [Forge, the Git assistant](examples/forge/README.md) |
| Turn my own examples into a repeatable course | [Course schema and Python walkthrough](docs/RUNTIME.md) |
| Understand why an answer changed | [Inspect the frozen model](COOKBOOK.md#look-inside-a-frozen-model) |
| Run an existing training or inference workflow | [Developer guide](docs/DEVELOPER_GUIDE.md) and [API index](docs/SYMBOLS.md) |
| See a previous experiment or reproduce it | [Versioned examples](COOKBOOK.md) and [engine status](docs/ENGINES.md) |

## Train your first adapter

For the Forge scripts, [download the matching source](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v9.0.0.zip), unpack it and open the top-level directory. Pick one local backend. Use a supported, already downloaded, dense checkpoint such as Qwen2.5-0.5B or SmolLM2-360M. Forge needs Git on your path. Choose an empty **private directory outside your source tree**.

```bash
python -m pip install 'origami-local[apple]==9.0.0'    # Apple Silicon
# python -m pip install 'origami-local[hf]==9.0.0'     # alternatively, PyTorch + Transformers
export MODEL=/path/to/local/checkpoint
export RUN="$HOME/.origami/forge-first"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" inspect
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" teach
origami runtime status --run "$RUN"
origami runtime dashboard --run "$RUN" --out "$RUN/report.html"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" chat
```

Type `/skills`. If `diff` is active, try `diff notes.md show the patch for this file` and then ask to hide it. An example of a draft is `notes.md diff`. Forge never edits your files. It uses Git in a scratch directory to check attribute effects. You still judge whether it understood the request. A missing skill means qualification blocked it or you disabled it.

## What makes it recursive?

1. **During practice**, earlier accepted answers can change the next training batch. Review requires a checker supplied by the application.
2. **Between skills**, Evolve can start from an approved adapter and learn which kind of repair previously worked. Both kinds of transfer are opt-in. Approved skills remain available when transfer is off.
3. **After training**, your application explicitly selects an approved skill or the frozen base. New evidence can start another checked course. Chat alone never trains the model.

A skill can be a LoRA adapter or a small reader of frozen hidden states. Evolve selects one using development examples, then qualifies that one. Your base checkpoint stays unchanged.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/rsi-loop-mobile.svg">
  <img src="docs/art/rsi-loop.svg" alt="Recursive practice, verification and retention of a skill" width="100%">
</picture>

## Use it in Python

```python
import os
from origami import LearningRuntime

engine = LearningRuntime.from_pretrained(os.environ["MODEL"], directory=os.environ["RUN"])
report = engine.report()
print("Approved skills", sorted(report["active"]))
if "diff" in report["active"]:
    with engine.serve() as ask:
        print(ask("diff", ["Git attribute diff. Show the patch.\nState:"]))
```

A draft requires review before action. [Learn how to check one answer, retry once, reverse an update and export a skill](docs/RUNTIME.md).

## Does recursive practice help?

A growing library of approved skills is useful. It takes a separate experiment to show that earlier experience makes later learning better. [We tested these claims separately on two local models](docs/RUNTIME_RESULTS.md). In the later lessons, combining both types of history solved 20 of 192 opposing pairs. Transferring only adapter weights solved 36. We found no evidence of compounding. See the [earlier practice experiments](COOKBOOK.md#does-recursive-practice-help) for other tasks.

## Try it without a model

Run `origami evolve demo` after [installing in a fresh Python environment](docs/START.md#install-and-open-the-workbench). The demo replays two earlier experiments. Look for the incident result.

~~~text
Incident alerts · recorded SmolLM2-135M
Final audit    128/128 correct    64/64 pairs    0/130 old answers lost
Forced on    128/128 correct    64/64 pairs    3/130 old answers lost
~~~

**Same adapter. Three extra mistakes when it's always on.** The final audit switches the adapter on for matching prompts. The forced-on check applies the same adapter to every prompt. Both get every new alert right. Only one keeps all 130 previously correct answers on this test.

[Safety and disclosure](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
