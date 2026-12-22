<h1 align="center">
<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI · Relational intelligence for LLMs. Ori, a folded paper robot, inspects three model layers.">
</picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/origami-local/"><strong>PyPI</strong></a> ·
  <a href="docs/START.md">Installation</a> ·
  <a href="#use-your-own-model">PyTorch &amp; MLX</a> ·
  <a href="docs/EVOLVE.md">Evolve</a> ·
  <a href="docs/GENERATION.md">Train</a> ·
  <a href="docs/SENSITIVITY.md">Receiver lab</a> ·
  <a href="#should-i-use-this-edit">Calibrate</a> ·
  <a href="docs/USE_CASES.md">Recipes</a> ·
  <a href="docs/PANEL.md">Benchmarks</a>
</p>

**ORIGAMI is a lightweight relational intelligence framework for pretrained language models.** Measure how a model represents a relationship, learn a change from examples, reconstruct a missing representation and test a reversible edit while the weights stay frozen.

## Teach a new trick. Catch the ones it forgot.

**[ORIGAMI Evolve](docs/EVOLVE.md)** gives a local model a practice loop. Your application checks its answers. ORIGAMI trains a removable adapter on verified attempts, rolls back bad rounds and checks a separate set of prompts before saving. The original weights stay available.

> **HIGH** → `page now` · **LOW** → `log only`
>
> Same incident. Change one field. Does the model actually change its answer?

Open **Training → Evolve**. Replay one run where the tiny model solved all 64 incident pairs. Switch to **Force adapter on**. Three old answers break. Now pick **Inventory orders** to see a case where putting examples in the prompt beat training. Both recordings come from local SmolLM2-135M runs on synthetic tasks. [See both seeds, controls and costs.](docs/EVOLVE.md#what-happened)

## Try it without a model

Run these commands from any folder in a [Python 3.11 or 3.12 environment](docs/START.md).

~~~sh
python -m pip install --upgrade origami-local
origami ui
~~~

**Developing from source?** Install `python -m pip install ".[art]"` from this checkout for the [local training walkthrough](docs/EVOLVE.md#run-a-complete-example). Use `python -m pip install .` for just the recorded Workbench. The published package can lag this checkout.

**Full-weight protection · [Relational Invariant Preservation](docs/INVARIANTS.md)**

Can the next training step break a Python function your model already knows? Open **Training → Before an update**. Watch the forecast, the proposed mistake and the correction. On two small decoders the watched answers survived. Some unseen arithmetic answers still broke. [Try the local training recipe](docs/PRESERVATION.md#try-it) from the checkout.

**Command learning · [Full generative fine-tuning](docs/GENERATION.md)**

Ben is on call and Sam is away. The model should write `page Ben now`. Swap their roles. Does the answer change to `page Sam now`? Did it lose a Python completion it knew yesterday?

Open **Training → Free generation** to inspect a recorded run. Train all weights on your own prompt and response examples, then check for lost answers before exporting a standalone model. [Try the example](examples/generative/train.py) · [What worked, what broke](docs/GENERATION.md#results)

**Two-choice training · [Adaptive Relational Training](docs/LEARNING.md)**

Teach a support model to flag urgent incidents. Did it forget where billing requests go? Open **Training** to replay a real four-task run. Compare what the training monitors predicted with what the model got right on unseen questions. Then [try your own two-choice tasks](examples/continual/train.py). Training is optional and exports a separate model.

On SmolLM2-360M, guarded distillation raised average accuracy from 49.91% to 54.08%. We saw fewer severe drops and slower learning. Stronger relational weighting scored 52.85%. [See controls and costs](docs/LEARNING.md#what-happened).

**Receiver analysis** · [Receiver lab](docs/SENSITIVITY.md) asks whether the model can use a signal before you spend time learning to steer it. Open the SmolLM2 replay. Watch the verb change, then see why the guard still says **Preserve**. Switch to DeBERTa to see what happens when earlier layers barely respond.

**Calibrate** · Open [Calibrate](#should-i-use-this-edit) to compare an edit that helped with one that would have made things worse. Both examples work offline. Run `origami --version` to check your install.

The **Workbench** opens in your browser. The included recordings run locally without a GPU, model download, API key or Git clone.

**Convince the model the boat is blue.** In **Direction lab**, choose **Recorded → SmolLM3 → Color shift**. Set strength to **0.5**. At layer **27**, the model’s top word changes to *blue*. Switch to layer **9** and it stays *red*. The boat, for the record, is still red.

Press **Ctrl+C** in the terminal to stop. Prefer the terminal? Run `origami intrinsic demo` for a synthetic reconstruction check. Expect **48/48**.

[Windows, macOS and Linux setup](docs/START.md) · [Take the Workbench tour](docs/WORKBENCH.md) · [First notebook](examples/portable/First_steps.ipynb)

## One change, three questions

Show a coding assistant three examples of an API change. ORIGAMI can build a target representation for a fourth call *before it sees any proposed patches*. It ranks the proposals, then a separate syntax check guards the arguments.

~~~diff
-client.fetch("invoices", timeout=10)
+client.retrieve("invoices", timeout=10)
~~~

| What should change? | What should carry over? | Who checks? |
|---|---|---|
| `client.fetch` → `client.retrieve` | The endpoint and timeout | ORIGAMI ranks patches. A syntax check rejects extra changes. |
| One narrator → a party | The setting and character names | Separate prompts test the voice. Protected prompts bypass the edit. |
| A deployment status → another model’s representation | The state of each service | A fixed classifier on the second model tests what survived the transfer. |

The **receiver** is whatever uses the representation next. It might be the remaining layers of your LLM, a second model or a classifier. ORIGAMI’s receiver-aware controls help you check whether a change helps, interferes with other behavior or should be skipped. You supply the examples and the behavior you care about.

## See a relationship move through a model

We changed *online* to *offline* in paired descriptions of a router, a server and a worker. ORIGAMI learned what changed in the signals between layers. We then applied that pattern to a **database** while keeping the prompt fixed.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/status-mobile.svg">
  <img src="docs/art/status.svg" width="100%" alt="SmolLM2, same online database prompt. Top next token Active at 15.4%, closed at 19.3% after a temporary layer 24 edit, then Active at 15.4% when removed.">
</picture>

We deliberately pushed the model to contradict its prompt. Removing the edit restored every original next-token score. That proves the signal reached the answer. Whether it *should* is a separate question.

[Run this example](examples/field/status_probe.py) · [Inspect the measurements](docs/USE_CASES.md#3-stress-test-a-monitoring-assistant) · [See the math](docs/WORKBENCH.md#under-the-hood)

## Use your own model

Choose **one** block. Each installs the full base package plus a model backend, then measures how the word *offline* changes the model’s internal state. The first run with `--download` fetches [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) from Hugging Face. Already have weights? Replace `smollm2` with a [supported local folder](docs/PORTABLE.md#choose-a-model) and remove `--download`.

**PyTorch · CPU, NVIDIA or Apple MPS**

~~~sh
python -m pip install --upgrade "origami-local[hf]"
origami model measure smollm2 "The server is online." "The server is offline." --backend hf --download
~~~

**MLX · Apple Silicon**

~~~sh
python -m pip install --upgrade "origami-local[apple]"
origami model measure smollm2 "The server is online." "The server is offline." --backend mlx --download
~~~

Look for `layers`, `last` and `pooled` in the JSON. At each layer, ORIGAMI compares the two prompts at the final token and across the whole prompt. A cosine near 1 means the measured vectors point in similar directions. Two sentences can still say opposite things.

### Try a reversible edit in Python

Run this in the same environment after the measurement above. The package is called `origami-local` on PyPI and `origami` in Python.

~~~python
import origami

backend = "hf"  # Change to "mlx" for the Apple Silicon install.
with origami.from_pretrained("smollm2", backend=backend) as model:
    change = model.learn([
        (f"The {s} is online. Status:", f"The {s} is offline. Status:")
        for s in ("router", "server", "worker")
    ])
    result = model.audit(
        "The database is online. Status:", change,
        layer=model.layers[-1], strength=0.5,
    )
    print("Before", repr(result["baseline"]))
    print("During", repr(result["intervention"]))
    print("Restored", result["restored"])
~~~

On our 360M run the top token went from *Active* to *closed*. Your tokens may vary. `Restored True` means the clean replay reproduced every original next-token score. The deliberately wrong answer shows why you also need a task check.

[Open a local model in the Workbench](docs/START.md#already-have-weights) · [Attach a loaded PyTorch model](docs/AUTONOMOUS.md) · [Check a proposal](docs/PORTABLE.md#check-a-proposal)

## Should I use this edit?

The [base install](#try-it-without-a-model) includes both replays. For live calibration, choose [PyTorch or MLX](#use-your-own-model) and run the following in that environment.

~~~sh
origami model discover
origami ui
~~~

**Open Calibrate.** Switch between **Replay · Edit** and **Replay · Preserve**. Both are real Qwen runs on fictional cinema notices. The question is whether everyone can see captions on the screen. A personal caption reader doesn't count. One edit passed two small checks. In the other replay, the model already had both practice answers right. Either way, inspect a trial to see which answers it broke.

**Bring your own task.** Select **Live · My model → Find local models**. Pick a trusted checkpoint, put `{text}` in your question, and enter pairs that differ in one fact. Give practice and confirmation their own examples of **both** answers. Add unrelated prompts to protect, then a new case. Choose **Run calibration**. **View Python** shows the equivalent code. For a discovered model, the snippet resolves the same cache entry locally. Custom folders require your path. Reuse a task with **Paste a task or reuse an export**. Exported JSON includes your prompts.

`origami model discover` lists candidate folders from Hugging Face and LM Studio without loading weights. Use `origami model discover "/path/to/models"` elsewhere. For example, pass `"~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/<revision>"` with the actual revision from discovery to `origami ui --model "YOUR_FOLDER" --backend hf`. Dense Llama, Qwen2, Qwen3 and Mistral use HF safetensors. MLX supports selected SmolLM2, SmolLM3 and LFM3 layouts. The loader checks compatibility. GGUF and adapter-only folders won't work.

### Try it in Python

The example uses Qwen2.5-0.5B. To cache it first, run `origami model info qwen2.5 --backend hf --download`. You can also use a discovered folder or the previously cached `"smollm2", backend="mlx"` on Apple Silicon. These are **two single-token choices**. The leading spaces matter.

~~~python
import origami

def ask(note):
    return ("Community film listings. Does everyone see captions or subtitles "
            "on the main screen? Devices alone do not count. Answer Yes or No.\n"
            f"Listing: {note}\nAnswer:")

with origami.from_pretrained("qwen2.5", backend="hf") as model:
    guide = model.calibrate(
        pairs=[
            (ask("Captions on the movie for everyone."), ask("Caption glasses at the booth. No text on the film.")),
            (ask("Open captions. No receiver needed."), ask("Captions only on personal receivers.")),
            (ask("Subtitles printed on the film."), ask("No subtitles on this print.")),
        ],
        checks=[
            (ask("Shorts night - OPEN CAPTIONED, always on the big screen."), " Yes"),
            (ask("No printed words on the screen. Reserve a caption headset."), " No"),
        ],
        confirm=[
            (ask("English subtitles are embedded in the movie."), " Yes"),
            (ask("Hearing loop working. Captions will not appear over the movie."), " No"),
        ],
        protected=["Two plus two equals", "The capital of France is"],
        choices=(" Yes", " No"),
        min_margin=0.2, min_mass=0.1,  # illustrative review limits
    )
    print(guide.action, guide.reason, guide.layer, guide.strength)
    prompt = ask("Captions on your phone, never on the screen.")
    scores = model.score_choices(prompt)  # default choices are " Yes" and " No"
    print(repr(scores["choice"]), repr(scores["top"]), scores["margin"], scores["candidates"])
    decision = guide.predict(prompt, allow_edit=True)
    print(decision["action"], repr(decision["answer"]))
    assert guide.predict("The capital of France is", allow_edit=True)["edited"] is False

    batch = guide.evaluate([
        (ask("All dialogue appears on screen during the matinee."), " Yes"),
        (ask("Text is visible only on a borrowed handheld device."), " No"),
    ], allow_edit=True)
    for policy in ("original", "guided", "threshold"):
        print(policy, batch[policy])
    print("Added", batch["gained"], "Lost", batch["lost"], batch["work"])
~~~

**Would you actually get a better answer?** Open **Evaluate a batch** in Live mode. Give it fresh labeled cases. Compare right, wrong and referred decisions. The original and guided policies share the limits you set before calibration. The practice cutoff always chooses, sending equal scores at the cutoff to the second label. No extra model calls are needed for either comparator.

On our recorded Qwen run with both limits at zero, layer 18 at strength 0.1 fixed one practice mistake and one confirmation mistake. A simple cutoff on the original scores also got both confirmation answers right. Expand **Could a simple cutoff work?** to compare them.

The guide returns `intervene` only when the edit improves both raw choices and answers delivered after review limits, with no correct answers lost or fresh errors introduced on practice and confirmation. Ties resolved and wrong answers corrected are shown separately. Protected prompts must keep their top token with limited drift. Otherwise `guide.action` is `preserve`. A failed replay closes the session. Only set `allow_edit=True` for an in-scope prompt. Protected prompts bypass the edit even then.

`choice` is the winner between your two labels. `top` can be any token in the vocabulary. `margin` is the first logit minus the second. `probability` includes the full vocabulary. `conditional` compares just the pair. A 99% preference between two unlikely answers can still be a poor bet. The optional limits above are illustrative. A tie, narrow gap or low combined probability returns `review` with no answer. Check for missing evidence separately. Inspect `guide.report["trials"]` for individual fixes and regressions. These small examples demonstrate controls, not deployment accuracy. [Calibration guide](docs/CALIBRATION.md)

## What can I build?

Everything above works with pip alone. For the example scripts and benchmarks below, [download the examples and notebooks](https://github.com/severian42/ORIGAMI-AI/archive/refs/heads/main.zip) and open a terminal in the extracted folder. Keep your Python environment active. The scripts run against your installed package.

Try the coding assistant with the cached model. For MLX, replace `hf` with `mlx`.

~~~sh
python examples/field/coding.py smollm2 --backend hf
~~~

The demo removes the only valid patch first. Look for **Review required** before the correct diff. [Try the same test on shipment records](examples/field/shipments.py).

| Application | Run it on PyTorch or MLX |
|---|---|
| Roleplaying game | [Test a narrator change](examples/field/roleplay.py) and compare with a plain prompt rewrite. Keep the original when calibration fails. |
| Coding assistant | [Propose an API migration](examples/field/coding.py) and check the syntax tree before showing the diff. |
| Model interoperability research | [Learn a map between two hidden spaces](examples/field/interoperability.py) and test it with unseen services and shuffled pairs. |
| Developer support | [Find a dependency version](examples/field/runtime_version.py) with source offsets. Escalate conflicting records. |
| Operations | [Stress-test a monitoring assistant](examples/field/status_probe.py) and check that the clean scores come back. |
| Customer service | [Investigate a disputed refund](examples/field/inspect_refund.py) and export a verifiable report. |
| Release engineering | [Test a region switch](docs/ACCEPTANCE.md) while protecting unrelated behavior. |

[Walk through the recipes](docs/USE_CASES.md) · [First steps notebook](examples/portable/First_steps.ipynb)

## Can it make a small model better?

**Try moving the options.** If a model picks the last option every time, can its hidden states still tell a great movie from a terrible one? ORIGAMI can learn from how the hidden state changes when the choices trade places.

We tested SmolLM2-360M on **2,582 questions across seven public tasks**. On SST-2 sentiment, the same trained model answered the same 872 questions three ways.

| What the receiver used | Correct | Accuracy |
|---|---:|---:|
| First presentation | 494 | 56.7% |
| Both orders, average the scores | 649 | 74.4% |
| Both orders, read the change in the hidden state | **729** | **83.6%** |

The last two used identical model calls. With two options, the contrast calculation is equivalent to ordinary ridge regression on the difference between the two hidden states. The useful operation here is changing the presentation and measuring the response. A small readout learned from labeled examples fixed 129 mistakes and introduced 49. Even with the original 360M weights frozen, the selected readout got **702/872**.

**How far did that travel?** Across the three primary tasks, the joint pipeline scored 68.99% against 68.66% for the development-selected comparison. The interval includes a tie. Ordinary cross-entropy training paired with ORIGAMI’s readouts reached 69.95%. The most useful part of this run was learning how to read a model and checking the tradeoffs task by task.

**What about a new subject?** With no science examples in fine-tuning, the joint model got 292/570 on ARC-Easy versus 265 for ordinary fine-tuning using the same averaging rule. The difference on ARC-Challenge was two answers. [See how reversing the choices changes the result](docs/PANEL.md#does-the-order-of-the-other-options-matter).

**Explore the evidence offline** from the extracted folder with the base install. Open `panel.html` and try **Geometry** or **Transfer**. One model appeared to match its teacher nearly 80% of the time by always answering Yes.

~~~sh
python examples/benchmark/verify_panel.py --archive
python examples/benchmark/scale.py demo --out panel.html
~~~

[Run the seven-task notebook](examples/benchmark/Multitask.ipynb) · [Use only the frozen compiler](docs/PANEL.md#skip-the-fine-tunes) · [Inspect a new answer](docs/PANEL.md#inspect-your-own-example) · [Scores, costs and controls](docs/PANEL.md)

The notebook runs **Train → Compiler → Inference** in MLX or PyTorch. Optional full training updates separate copies of the model. The original stays intact. [Earlier 135M tests on both backends](docs/BENCHMARKS.md) · [Other evidence](docs/EVIDENCE.md)

## Why another framework?

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/methods-mobile.svg">
  <img src="docs/art/methods.svg" width="100%" alt="Retrieval adds context to the prompt. LoRA learns a low-rank update. ORIGAMI can temporarily change an activation between frozen layers.">
</picture>

Use retrieval to bring in missing facts. Evolve uses LoRA for a persistent, removable update. Use ORIGAMI to learn a relationship from pairs, reconstruct a missing representation or try a reversible change inside a model. All three can work together.

The practical advantage is one workflow for learning a change, trying it on a new case, protecting other behavior and checking the result. A [full audit](docs/ACTIVATION_AUDIT.md) can replay a saved state in a clean run. You can also [train a separate task model](docs/RELEASE.md#compiler-inference-and-training) or [study interactions between signals](docs/GEOMETRY.md).

## One more use for it · debugging

A support bot has to tell a refund *request* from a completed *payment*. We gave two models four fictional tickets and swapped the answer order on each. Both got **4 of 8** first answers right.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/refunds-mobile.svg">
  <img src="docs/art/refunds.svg" width="100%" alt="Same refund request, choices reversed. SmolLM2 picks Sent then Pending, always the second option. Qwen2.5 picks Pending both times. Dots mark picks.">
</picture>

**SmolLM2 picked the second option every time.** Swapping the choices flipped its answer. **Qwen2.5 always picked Pending**, even when the ticket said *sent*.

One score hid two different problems. ORIGAMI lets you turn each into a regression test and see which part of a proposed fix actually helped. [Inspect all 16 decisions](src/origami/workbench/refunds.json) · [Test design and limits](docs/USE_CASES.md#1-debug-a-support-bot)

Meet [Ori](docs/art/ori.svg), our paper robot. Checks both sides. Still folds under pressure.

[Logo kit](docs/BRAND.md) · [Engine status](docs/ENGINES.md) · [Contributing](CONTRIBUTING.md) · [Safety](SECURITY.md) · [Changes](CHANGELOG.md) · [MIT license](LICENSE) · [Notices](NOTICE.md)
