<picture>
  <source media="(max-width: 620px)" srcset="docs/art/evolve-mobile.svg">
  <img src="docs/art/evolve.svg" width="100%" alt="ORIGAMI Evolve. Teach your local model a skill. See what it forgot.">
</picture>

<p align="center">
  <a href="#train-your-first-adapter"><strong>Quickstart</strong></a> ·
  <a href="#bring-your-own-data">Custom task</a> ·
  <a href="docs/DEVELOPER_GUIDE.md"><strong>Developer guide</strong></a> ·
  <a href="docs/API.md">API reference</a> ·
  <a href="llms.txt">LLMs</a> ·
  <a href="examples/generative/Evolve.ipynb">Notebook</a> ·
  <a href="https://pypi.org/project/origami-local/">PyPI</a>
</p>

# ORIGAMI

**Teach a local language model a new skill. Find out exactly which old answers it breaks.**

ORIGAMI is a relational intelligence library for pretrained language models. Its training loop, **Evolve**, lets a model practice with a checker you trust, train a removable LoRA adapter and decide whether that adapter earned a place in your app. Your base checkpoint stays intact.

Suppose your on-call bot reads this alert. Change just one word.

~~~diff
  Alert 92 on mail.
- Severity: HIGH   →   page now
+ Severity: LOW    →   log only
~~~

A model that always pages you gets 50% accuracy and **zero complete pairs**. Your phone will know the difference. Evolve checks both answers together, then asks whether the bot can still do other things, like copy the ticket number.

| What do you want to do? | Start here |
|---|---|
| See a successful run and a rejected one without downloading weights | [Offline demo](#try-it-without-a-model) |
| Train, inspect and load a verified adapter | [First run](#train-your-first-adapter) · [Python](#use-it-in-python) |
| Replace the lesson, verifier or protection checks | [Custom data](#bring-your-own-data) · [Developer guide](docs/DEVELOPER_GUIDE.md) |
| Search a catalog by describing a job | [Shelf Finder](#find-a-tool-without-knowing-its-name) |
| Inspect or steer a frozen model, or track a relationship without a model | [Inference and Compiler examples](docs/DEVELOPER_GUIDE.md#work-without-training) |

## Try it without a model

Use a [fresh Python 3.11 or 3.12 environment](docs/START.md#install-and-open-the-workbench). Install `origami-local`, import `origami`.

~~~sh
python -m pip install -U origami-local
origami evolve demo
origami ui
~~~

Open **Training → Evolve**. In the recorded alert run, turn on **Force adapter on** to see three old answers break. Switch to **Inventory orders** to see why Evolve refused to export. Press Ctrl+C to stop the local server.

## Train your first adapter

**1. Install and check your model.** The package includes the alert lesson. No clone, account or API key needed for this example.

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --check
~~~

This downloads [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) once and checks the lesson and tokenizer without training. Already have a compatible model? Use its directory in place of `smollm2-135m` throughout and omit `--download`.

**2. Let it practice.** Pick a new output folder. This run uses the v1.9 options for paired practice and a size check after each optimizer step.

~~~sh
origami evolve run --model smollm2-135m --rehearsal adaptive --step-projection --out origami-runs/alerts
~~~

The model tries answers, checks them against the lesson and practices verified opposites together. If a retry only fixed “HIGH,” Evolve can fill that practice slot with a trusted pair while it waits for “LOW.” Rounds that fail validation roll back. [How adaptive rehearsal works](docs/REHEARSAL.md)

**3. Open `origami-runs/alerts/index.html`.** Check complete pairs, lost answers and how often each practice prompt was reused. Turn on **Force adapter on** to see how much protection comes from bypassing the adapter.

| End of run | What to do |
|---|---|
| **Export passed** | Keep `report.json` and `skill.safetensors` together. Try the same base model below. |
| **Export blocked** | Read `reasons` in `report.json`. Keep using the base. A blocked run has no adapter. |
| **No report** | Check the terminal error, run `--check` and choose a fresh output path. |

~~~sh
origami evolve compare origami-runs/alerts --model smollm2-135m --text "Alert 92 on mail.\nSeverity: HIGH\nAction:"
~~~

`original` is the frozen answer. `deployed` is the answer your app would get. `routed` says whether the adapter was selected. A missing completion appears as `null`.

## Use it in Python

After a pass, load the verified pair of files once and send a batch of raw prompts. Use a cached model ID or the same local folder as training.

~~~python
from pathlib import Path
from origami.evolve import load_verified

run = Path("origami-runs/alerts")
prompts = [f"Alert 92 on mail.\nSeverity: {level}\nAction:" for level in ("HIGH", "LOW")]
with load_verified("smollm2-135m", run / "skill.safetensors", run / "report.json") as model:
    print(model.route(prompts))                     # True selects the adapter
    print(model.generate(prompts, original=True))   # bypass it
    print(model.generate(prompts))                  # None means review this result
~~~

Want the entire training loop in your application? [Copy the Python integration](docs/DEVELOPER_GUIDE.md#train-from-python) or [open the standalone script](examples/generative/custom_evolve.py). The [API reference](docs/API.md) covers settings, callbacks, return values and failure cases.

## Bring your own data

**Try a second skill with no dataset download.** A CI bot should send a failed build for investigation even if the last build passed. Save this as `make_builds.py`. The source contains 64 builds with two possible outcomes each.

~~~python
from origami.evolve import prepare, save_lesson, validate

rows = []
for build in range(64):
    previous = "PASS" if build % 2 else "FAIL"
    for current, queue in [("PASS", " ready"), ("FAIL", " investigate")]:
        rows.append({
            "build": build,
            "log": f"Build {build}\nPrevious: {previous}\nCurrent: {current}\nQueue:",
            "queue": queue,
        })

lesson = prepare(rows, prompt="log", answer="queue", pair="build")
lesson["settings"].update(rehearsal="adaptive", step_projection=True)
print(validate(lesson))
save_lesson(lesson, "builds.json")
~~~

~~~sh
python make_builds.py
origami evolve run --model smollm2-135m --lesson builds.json --check
origami evolve run --model smollm2-135m --lesson builds.json --out origami-runs/builds
~~~

After a pass, try a build outside the training set.

~~~sh
origami evolve compare origami-runs/builds --model smollm2-135m --text "Build 94\nPrevious: PASS\nCurrent: FAIL\nQueue:"
~~~

On one SmolLM2-135M run, the deployed answer was `investigate`. The adapter got **10/10 complete test pairs**. With routing it preserved 114/114 previously correct answers. Forced on everywhere, it lost 16. This is a synthetic wiring check. A real CI system should use the build status directly.

<details>
<summary><strong>Use a CSV or JSONL file instead</strong></summary>

Supply at least 48 distinct prompts. This example assumes `question`, `response` and `case_id` columns. Each ID joins exactly two prompts with different correct answers.

~~~sh
origami evolve prepare support.jsonl --prompt question --answer response --pair case_id --out support.json
origami evolve run --model smollm2-135m --lesson support.json --rehearsal adaptive --check
origami evolve run --model smollm2-135m --lesson support.json --rehearsal adaptive --out origami-runs/support
~~~

For independent rows, omit both `--pair case_id` and `--rehearsal adaptive`. Keep the [official evaluation split and your own protected skills](docs/DEVELOPER_GUIDE.md#design-the-lesson) separate.

</details>

<details>
<summary><strong>Use a Hugging Face dataset</strong></summary>

This streams from the SST-2 training split and selects 128 examples. Each label is an integer. Supply label names in ID order. These independent reviews use individual scoring.

~~~sh
origami evolve prepare hf://stanfordnlp/sst2 --download --split train --prompt sentence --answer label --labels negative positive --template "Review: {text}\nSentiment:" --out reviews.json
origami evolve run --model smollm2-135m --lesson reviews.json --check
origami evolve run --model smollm2-135m --lesson reviews.json --out origami-runs/reviews
~~~

[How to score the official validation split](docs/LESSONS.md#check-the-official-validation-split)

</details>

**Before using real data**, replace the bundled protection examples with behavior your users rely on. The [developer guide](docs/DEVELOPER_GUIDE.md) shows how to do that, add a custom verifier and [send unsupported requests to review](docs/DEVELOPER_GUIDE.md#serve-or-request-review).

## Find a tool without knowing its name

A visitor walks into a lending library. “I need both hands free while filming myself.” The inventory says **Tripod**. Can the model connect those two descriptions?

**[Shelf Finder](examples/shelf_finder/README.md)** reads a CSV catalog and suggests up to three shelf locations. It uses ORIGAMI to read a frozen model's hidden states and combines them with text search. No adapter training required.

From the [repository root](docs/START.md#scripts-and-notebooks), try this with the Evolve install above. Omit `--download` for a cached model.

~~~sh
python examples/shelf_finder/shelf.py --model smollm2-135m --download --brief "I need both hands free while filming myself"
~~~

The first result in our run was **C4 · Tripod**. On 48 supported synthetic requests the combined search found the right item in **32 shortlists**, compared with **23** using text alone. It also made suggestions for 6 of 24 requests the library couldn't fulfill, including a tripod for someone who needed a camera. Staff make the final call.

[Try your own inventory](examples/shelf_finder/README.md#bring-your-own-inventory) · [Read the vectors in Python](docs/DEVELOPER_GUIDE.md#read-a-batch-of-hidden-states) · [Check the results and costs](examples/shelf_finder/README.md#what-worked)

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
