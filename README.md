<picture>
  <source media="(max-width: 620px)" srcset="docs/art/evolve-mobile.svg">
  <img src="docs/art/evolve.svg" width="100%" alt="ORIGAMI Evolve. Teach your local model a skill. See what it forgot.">
</picture>

<p align="center">
  <a href="https://pypi.org/project/origami-local/"><strong>PyPI</strong></a> ·
  <a href="#train-your-first-adapter">Quickstart</a> ·
  <a href="#bring-your-own-data">Hugging Face datasets</a> ·
  <a href="examples/generative/Evolve.ipynb">Notebook</a> ·
  <a href="docs/WORKBENCH.md">Workbench</a> ·
  <a href="docs/FIELD_GUIDE.md">Inference &amp; steering</a> ·
  <a href="docs/EVOLVE.md#what-happened">Results</a>
</p>

# ORIGAMI

**A local training and relational intelligence library for pretrained language models.** Give your model a task, a way to check its answers and a few things it already does well. **Evolve** lets it practice, trains a removable LoRA adapter on verified answers, then checks whether the new skill cost you an old one.

**New in 1.9 · Don’t let one lucky retry run the lesson.** If a model only fixes “left” after a hint, it can practice “left” so often it forgets “right.” Evolve can now rehearse both sides together and show you exactly how often each source was used. Try `origami evolve run --model ./model --rehearsal adaptive --project --out practice`. [See the controls and limits](docs/REHEARSAL.md).

**Give your model a review queue.** Show it requests that look familiar but belong elsewhere. Set an error budget, teach contrasting examples and inspect each changed answer locally. [Run the paired example and check the failure cases](docs/REVIEW.md). After installing the Evolve extra, try `origami evolve init --review alerts.json` and `origami evolve run --lesson alerts.json --model ./model --out trial --predictions`.

Imagine a tiny model reading the on-call inbox.

~~~diff
  Alert 92 on mail.
- Severity: HIGH   →   page now
+ Severity: LOW    →   log only
~~~

One field changed. Did the answer change with it? Ask for the ticket number instead. Did your new adapter just teach the model to say `page now` to everything?

That's a real failure mode. One of our early runs scored **50% accuracy and solved zero complete pairs**. Evolve blocked the export.

## Try it without a model

~~~sh
python -m pip install -U origami-local
origami evolve demo
origami ui
~~~

Open **Training → Evolve**. Choose **Force adapter on**. Watch three previously correct answers break. Switch to **Inventory orders** to see an adapter lose to eight examples in the prompt. These are recorded runs. No weights, API keys or training required.

## Train your first adapter

Use a fresh [Python 3.11 or 3.12 environment](docs/START.md). The wheel includes a complete synthetic lesson. No repo clone or notebook required.

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --out origami-runs/alerts
~~~

This downloads [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and runs locally. It never contacts a pager. Already have a dense Hugging Face checkpoint? Replace `smollm2-135m --download` with its folder path. Add `--check` to check the model, tokenizer and lesson before training.

**Open `origami-runs/alerts/index.html`** in your browser. You get a local Workbench with your own results, even if the audit rejected the adapter. On a pass, try a new input in the same environment.

~~~sh
origami evolve compare origami-runs/alerts --model smollm2-135m --text "Alert 92 on mail.\nSeverity: HIGH\nAction:"
~~~

On one Mac, the before and after looked like this.

~~~json
{"routed": true, "original": "1", "deployed": "page now"}
~~~

The original weights stay frozen. The adapter and prompt switch live in `skill.safetensors`. A blocked audit exits with code 2 and leaves a report without an adapter. Use a new folder for each run.

## Bring your own data

For short answers that can be checked exactly, start with a CSV, JSONL, JSON array, Parquet file or a saved Hugging Face Dataset. This example expects columns called `question` and `response`. Use at least 48 distinct prompts.

~~~sh
origami evolve prepare support.jsonl --prompt question --answer response --out lesson.json
origami evolve run --model ./my-model --lesson lesson.json --check
~~~

Or pull 128 examples from the [SST-2 training split](https://huggingface.co/datasets/stanfordnlp/sst2) and teach the model to label reviews.

~~~sh
origami evolve prepare hf://stanfordnlp/sst2 --download --prompt sentence --answer label --labels negative positive --template "Review: {text}\nSentiment:" --out reviews.json
origami evolve run --model smollm2-135m --download --lesson reviews.json --out origami-runs/reviews
~~~

**Inspect the generated lesson before you train.** The bundled protection examples check arithmetic, code, capitals and ticket copying. Replace them with your own must-keep behavior. Add `--pair case_id` for genuine two-row contrasts. Without pair IDs the target is scored one answer at a time. [Data preparation, custom checks and split rules →](docs/LESSONS.md)

## Why use Evolve?

LoRA gives you small trainable updates. Evolve handles the decisions around them. Which attempts are worth practicing? Did the last round help? Should this request use the adapter? What would break if it were always active?

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/audit-loop-mobile.svg">
  <img src="docs/art/audit-loop.svg" width="100%" alt="On one synthetic run, 72 updates taught 128 alert responses. Routing lost zero previously correct answers. Always using the same adapter lost 16.">
</picture>

1. **Practice.** The current model tries a request. Your verifier checks the completion. Evolve can retry with examples, screen repetitive or unusual responses and revisit problems it missed.
2. **Learn.** Train a small adapter on accepted answers and optional teaching examples. Rehearse old skills. Keep a round only if it improves validation and passes the protection checks.
3. **Repeat.** The retained model supplies the next round of attempts. This bounded feedback loop is what we mean by **recursive self-improvement (RSI)**. The verifier, task and budget come from you.
4. **Audit.** Score fresh prompts against the original model. With routing enabled, measure the same adapter forced on everywhere. Look at individual lost answers, even when the average went up.

The relational part tracks how answers respond to a change in the input. The geometry comes from the model's own hidden states, token preferences and prompt embeddings. [See the math and its limits](docs/EVOLVE.md#what-changes-inside-the-receiver).

## Does it work?

| Task | What we observed | The catch |
|---|---|---|
| **Incident alerts** | On two seeds, paired lessons plus verified search got 128/128 on new contexts. Lessons alone got 115 and 73. | A simple rule solves this toy task. Search used more compute. Routing bypassed every old prompt. |
| **Movie reviews** | 669/872 on SST-2 validation versus 662/872 with eight examples in the prompt. | The adapter fixed 96 and broke 89. Seven net wins are inconclusive. |
| **Inventory orders** | Adapters got 65–67/128. Eight examples in the prompt got 94. | All four exports were blocked. Use the prompt. |

These runs used **SmolLM2-135M**. On alerts, ordinary replay plus the same search tied our extra relational penalty. We have evidence for the workflow and its checks. Universal forgetting prevention and a special advantage from the penalty remain open.

[Study and controls](docs/EVOLVE.md#what-happened) · [SST-2 reproduction](docs/LESSONS.md#check-the-official-validation-split) · [Full-weight preservation](docs/INVARIANTS.md) · [Raw aggregate counts](benchmarks/evolve.json)

## Use it in Python

~~~python
from origami.evolve import load_verified

folder = "origami-runs/alerts"
with load_verified("smollm2-135m", f"{folder}/skill.safetensors",
                   f"{folder}/report.json") as model:
    prompts = ["Alert 92 on mail.\nSeverity: LOW\nAction:"]
    print(model.route(prompts))
    print(model.generate(prompts))
~~~

Use [Evolve.fit](docs/EVOLVE.md#bring-a-real-task) with a trusted checker for tasks where several answers can be right. The [walkthrough notebook](examples/generative/Evolve.ipynb) shows practice, rollback, audit and deployment.

## Which models work?

| Workflow | Support |
|---|---|
| **Evolve training** | Dense PyTorch causal decoders using the Llama, Mistral, Qwen2 or Qwen3 layout, local safetensors or Hub IDs. CPU, CUDA or Apple MPS. Run `--check` first. |
| **Frozen inference** | [Hugging Face / PyTorch and MLX](docs/PORTABLE.md). Probe layers and test reversible activation changes without training. |
| **Offline Workbench** | Base install with NumPy. Explore recordings or open your own reports. |

Evolve currently needs the underlying dense model. GGUF, quantized checkpoints, MLX training and hosted chat endpoints aren't supported by this training path. A compatible architecture still needs suitable prompts, response limits and protected examples.

## More of ORIGAMI

| I want to… | Start here |
|---|---|
| Learn a relationship from examples and move it inside a frozen model | [Activation steering](docs/FIELD_GUIDE.md#try-a-reversible-edit-in-python) |
| Find out whether later layers can use that change | [Receiver lab](docs/SENSITIVITY.md) · [Calibration](docs/CALIBRATION.md) |
| Build a small reader or compile a decision rule | [Compiler](docs/PANEL.md#skip-the-fine-tunes) |
| Try a coding assistant, character consistency or cross-model alignment | [Field recipes](docs/USE_CASES.md) |
| Train all weights with pre-update checks | [Generative fine-tuning](docs/GENERATION.md) · [Preservation](docs/PRESERVATION.md) |

[Engine status](docs/ENGINES.md) · [Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Notices](NOTICE.md)
