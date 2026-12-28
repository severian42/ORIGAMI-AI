<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI · Bounded RSI for local LLMs · PyTorch and MLX">
</picture>

# ORIGAMI 10 · Bounded RSI for local models

**Teach a local model a skill, see which old answers broke, and decide which version gets the job.**

ORIGAMI is a local learning and inference library for PyTorch and Apple MLX. Its **bounded recursive self-improvement** engine, Evolve, lets a model practice on its own mistakes, train on verified corrections and save the skills that pass your tests. Your original model stays intact.

We tried this with a **135M-parameter model and eight labeled incident alerts**. With verified practice, it got **128/128 new alerts right in both runs**. All 114 previously correct answers on our protection test survived when the adapter was routed to its own task. [See the experiment and costs](#what-did-practice-buy-us).

[Read the demo](#try-it-without-a-model) · [Train locally](#train-your-first-adapter) · [Python API](#use-it-in-python) · [Results](#what-did-practice-buy-us) · [For coding agents](llms.txt)

```bash
python -m pip install origami-local==10.0.0
origami evolve demo
```

Why use Evolve alongside LoRA? Evolve adds a way to **find useful mistakes, decide what deserves another training round and undo a change without retraining**. You can also try a lightweight reader that uses the model's existing representations.

## One learning loop

Give the model examples, a way to check its work and a list of things it must keep getting right. **Evolve** spends a fixed budget practicing, compares a small adapter with a reader of the model’s hidden states, then tests the winner on unseen requests. Your app chooses when to use each approved skill. A failed attempt stays in the local report.

With a local checkpoint and the Apple MLX or PyTorch extra installed, try the included print shop. It teaches two decisions from signed orders. See whether an obsolete draft can fool the assistant.

```python
import os
from origami.api import Model

model = Model.load(os.environ["MODEL"], directory="origami-run")
course, panel = model.workshop()
print(model.inspect(course)["required_updates"])
run = model.evolve(course)
run.workbench.write("learning.html")
print(run.report()["readiness"])
```

[Install and teach your own task](docs/UNIFIED.md) · [Qwen3-4B study](docs/PROGRESSIVE.md) · [Run all seven lessons](examples/progressive/README.md)

**How did it do on Qwen3-4B?** On seven short-answer tasks, the unchanged model solved **24/84** pairs. Approved skills with frozen fallback solved **58/84**. The independently supervised version solved **63/84**. Starting each recursive lesson fresh tied inheritance. Keeping a single adapter active revealed a different result. [See exactly what survived and what failed](docs/PROGRESSIVE.md).

## The Music in the Bits

A jazz pianist walks into a club halfway through a set. She recognizes the tune in three bars. Then she sits down, plays in the original key and gets a very pointed look from the bassist.

To **recognize** the tune, she could ignore the key. To **join** the band, she needed it. What counts as useful information depends on who's listening and what they're trying to do.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/jazz-mobile.svg">
  <img src="docs/art/jazz.svg" width="100%" alt="Ori at the piano. B shifts each point of A up by one step and preserves the pattern. C has the same points as B in a different order.">
</picture>

Here's the same problem in a service that handles incident alerts. Your team defines the rule for this exercise.

| What the model sees | Expected action | What we're testing |
|---|---|---|
| Storage · severity HIGH | `page now` | Did it learn the action? |
| Billing · severity HIGH | `page now` | Can it ignore a change of service? |
| Billing · severity LOW | `log only` | Can it change its mind for the right reason? |

A model that always pages someone gets two out of three. Your on-call engineer gets woken up at 3 a.m. **Evolve scores the opposing requests together.** It can catch the shortcut even when the average looks good.

That's the idea behind ORIGAMI's **relational intelligence**. Start from the decision you need. Vary one detail at a time. Measure which differences the model can actually use. Then teach, test and preserve those distinctions.

## Try it without a model

Run the two commands at the top of this page in a fresh Python environment. We test with Python 3.12. The demo replays two recorded runs locally. No model download or API key required. Look for this result from the original alert exercise.

~~~text
Incident alerts · recorded SmolLM2-135M
Final audit    128/128 correct    64/64 pairs    0/130 old answers lost
Forced on    128/128 correct    64/64 pairs    3/130 old answers lost
~~~

**Same adapter. Three fewer mistakes.** A learned switch sends unrelated requests to the original model. Force the adapter onto every request and three previously correct answers break. Both settings get every alert right.

Now look at inventory. That candidate got only 13 of 64 opposing pairs right and lost an old answer. Evolve blocked the export. Run `origami ui` and open **Training → Evolve** to inspect both decisions, round by round.

## What makes it recursive?

A retry that gets the right answer helps once. Evolve can strip away the hint, train on the verified answer and let the updated model try again. That's the recursive part of **Bounded RSI**. Your application owns the answer checker, the budget and the rules for keeping an update.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/rsi-loop-mobile.svg">
  <img src="docs/art/rsi-loop.svg" width="100%" alt="Try, verify, train and validate. The retained adapter starts the next round. In one recorded run, first-try passes rose from 0 to 24 to 42 on 48 repeated practice prompts.">
</picture>

In that run, the model recovered 26 missed prompts on retry in round one. By round three, 42 of 48 passed on the first try. Those are **practice** results. Fresh requests tell us whether the skill traveled.

| You provide | Evolve handles |
|---|---|
| Examples of what should stay the same and what should flip | Tests both directions and records which answers changed |
| A trusted check, such as reference labels, tests or Git | Screens proposed corrections before using them for practice |
| A limit on rounds, updates and review | Trains a candidate, validates it and rolls back failed updates |
| Old skills to protect and acceptable losses | Counts regressions, including damage when a skill is forced on |
| The scope of each skill | Saves approved versions that your app can select, bypass or restore |

The base checkpoint stays frozen. The unified runtime lets your app select a skill explicitly. The alert demo above uses a learned switch. Ordinary chat never starts training. Carrying experience **between** skills is optional. The default starts each new skill fresh and keeps earlier approved skills available.

## What did practice buy us?

We tested harder synthetic alerts with unfamiliar wording, new IDs and distractions such as an old severity. Same SmolLM2-135M base, eight labeled examples and 72 optimizer updates per run. The two columns show different seeds.

| Training recipe | Seed 42 | Seed 73 |
|---|---:|---:|
| Paired examples alone | 115/128 | 73/128 |
| Add verified practice and replay | **128/128** | **128/128** |
| Add verified practice and a loss that protects old distinctions | **128/128** | **128/128** |

All three recipes scored **24/24 on validation**. The difference only showed up when we changed the questions. Each practice recipe got both sides of all 64 new pairs right. That makes verified practice the useful takeaway here. The extra loss wasn't necessary for this win.

Practice had a cost. With the same paired loss, generating and screening attempts added about 5 and 9 seconds respectively. The adapter used **233,472 trainable parameters**. Routing preserved 114 of 114 previously correct answers in this harder exercise, which used a different protection set from the recorded demo above. [Protocol and controls](docs/EVOLVE.md#what-happened) · [Run data](benchmarks/evolve.json)

<details>
<summary>Check the six training runs yourself with Python</summary>

Run this from the repository root. It reads the published measurements, so it needs no model or dependencies. The `only` runs use the paired lessons alone. The `invariant` and `replay` runs add verified practice.

~~~python
import json
from pathlib import Path

records = json.loads(Path("benchmarks/evolve.json").read_text())
for run in records["runs"]:
    if run["case"] != "transfer":
        continue
    audit = run["audit"]
    lost = sum(result["lost"] for key, result in audit.items() if key != "target")
    print(run["arm"], audit["target"]["correct"], "correct,",
          audit["target"]["both"], "complete pairs,", lost, "old answers lost")
~~~

To train a new model, use the [alert recipe](COOKBOOK.md#train-your-first-adapter). Its starter settings differ from the historical study.

</details>

### Where else has it helped?

| Developer question | Observed result |
|---|---|
| Can I stop repeating examples in every prompt? | On **872 SST-2 movie reviews**, the trained adapter scored 669 correct versus 662 with eight examples in the prompt. It used about 65% fewer padded decoding positions at inference. Training cost 56.3 seconds. The accuracy difference was inconclusive. [Measurements](docs/LESSONS.md) |
| Can I check whether the model actually learned my Git rules? | **Forge** checks attribute effects in a disposable Git repository. Across 16 courses, 880 failed practice attempts became verified answers on retry. All 528 saved qualification outputs matched after restart, including 56 errors. [What transferred and what failed](docs/RUNTIME_RESULTS.md) |
| Can I find out which previous answers an upgrade would break? | The **9.1 adapter swap** caught 100 regressions hidden inside a higher overall score. [See the adapter swap](#when-a-better-score-hides-forgetting) |

## Pick your starting point

| I want to… | Start here |
|---|---|
| Train the alert example with one command after installation | [Bundled exercise](COOKBOOK.md#train-your-first-adapter) |
| Build a local assistant with several removable skills | [Forge walkthrough](#train-your-first-adapter) |
| Use my own examples, checker or Hugging Face dataset | [Compile a course](docs/RUNTIME.md#bring-application-data) · [Prepare a dataset](docs/LESSONS.md) |
| Inspect or steer a frozen model during inference | [Direction lab](docs/START.md#install-and-open-the-workbench) · [Frozen model examples](COOKBOOK.md#look-inside-a-frozen-model) |
| Build a small independent decision tool | [Compiler and custom workflows](docs/DEVELOPER_GUIDE.md) |
| Connect an agent or integrate ORIGAMI into an app | [Agent instructions](llms.txt) · [API](docs/API.md) · [Python signatures](docs/SYMBOLS.md) |

**Version 10.0.0** · The [package](https://pypi.org/project/origami-local/) includes the CLI, Workbench and unified learning runtime. [Environment setup and troubleshooting](docs/START.md).

**Also available** · [Relational Mastery Verification](docs/MASTERY91.md) checks whether a decision survives rewording, reverses when it should and follows the right instruction when records conflict. Run `origami runtime init mastery.json --mastery` to create an editable example in a new directory. The checks are opt-in. Existing courses keep their original settings.

**Can my app actually use every field?** Run `origami runtime ready --run ./learning --require print --require courier`. A passing audit can include rejected lessons. A missing route makes this check exit 2. [Try the two-skill print shop](docs/READINESS.md) with a local model, separate unfamiliar requests and an offline report. Everything in the walkthrough comes with the Python package.

## Train your first adapter

**Already installed the package?** [Train a print shop assistant](docs/READINESS.md#1-start-with-the-installed-package) and [guard two fields in Python](docs/READINESS.md#6-guard-two-fields-in-python) without a checkout. The `deployment` section comes first in the CLI report. A fixed-label reader can confidently choose the wrong label on unknown inputs. Check those cases separately before letting a draft leave the app.

Let's give a local coding assistant a small, checkable job. **Forge** translates “show the patch for this file” into a proposed `.gitattributes` line. It can check Git's interpretation without editing your project.

Download the [matching example source](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v10.0.0.zip), unpack it and open the top-level directory. You'll need Git and a supported local checkpoint such as Qwen2.5-0.5B or SmolLM2-360M. Choose one backend in your virtual environment.

```bash
python -m pip install 'origami-local[apple]==10.0.0'   # Apple Silicon / MLX
# python -m pip install 'origami-local[hf]==10.0.0'    # PyTorch / Transformers
```

Set `MODEL` to your checkpoint directory. The example creates private run records outside the checkout.

```bash
export MODEL=/path/to/local/checkpoint
export RUN="$(mktemp -d)/forge"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" inspect
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" teach
origami runtime status --run "$RUN"
origami runtime dashboard --run "$RUN" --out "$RUN/report.html"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" chat
```

Type `/skills`. If `diff` qualified, try `diff notes.md show the patch for this file` and then `diff notes.md hide the patch for this file`. Look for `notes.md diff` and `notes.md -diff`. Git checks what each line does. You judge whether the model understood the request. Exit with `/quit`.

A missing skill can mean the candidate failed qualification. Open the HTML dashboard to see why. Move any run you want to keep from temporary storage to a private, durable location. [Forge commands and reproduction](examples/forge/README.md)

## Use it in Python

After training Forge, reuse the same `MODEL` and `RUN`. Ask the frozen base and the approved skill exactly the same question.

~~~python
import os
from origami import LearningRuntime

engine = LearningRuntime.from_pretrained(os.environ["MODEL"], directory=os.environ["RUN"])
active = engine.report()["active"]
print("Approved skills", sorted(active))

if "diff" in active:
    prompts = ["Git attribute diff. Show the patch.\nState:"]
    with engine.serve() as ask:
        print("Base ", ask(None, prompts))
        print("Skill", ask("diff", prompts))
else:
    print("No approved diff skill. Check the dashboard.")
~~~

On our Qwen2.5-0.5B walkthrough the base emitted `0`. The approved skill emitted `set`. In chat, the same model proposed `notes.md diff` for “show the patch” and `notes.md -diff` for “hide the patch.” Five of the eight skills qualified. That's one concrete example of what you can get out of a small local model. [Test it on unfamiliar wording](examples/forge/README.md#reproduce-the-16-courses).

### What's actually changing inside the model?

A **receiver** is the part that turns a model's internal representation into an answer. Sometimes the model already encodes a useful distinction and needs a better way to read it. Sometimes it needs training.

Evolve's unified runtime tries both. It learns a small **reader** from differences between paired hidden states and trains a **LoRA adapter** that changes how the model processes a request. It chooses one on development examples, then tests that candidate on separate qualification questions. A reader can choose from known labels. An adapter can generate text.

ORIGAMI adds the practice loop, the choice of receiver, the before-and-after tests and the ability to restore an approved version. [Inspect the math](docs/RUNTIME.md#what-changes-inside-the-model) · [Read the code](src/origami/evolve/runtime/engine.py) · [Learn to verify, disable and restore skills](docs/RUNTIME.md)

## When a better score hides forgetting

**The 9.1 adapter swap.** We asked the latest adapter to handle 2,880 earlier requests by itself, then switched back to each saved skill. This is what happened across the adaptive Qwen and SmolLM courses.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/skill-swap-mobile.svg">
  <img src="docs/art/skill-swap.svg" width="100%" alt="Correct answers rose from 2,671 to 2,719. The latest adapter fixed 148 mistakes and broke 100 correct answers. Restoring the earlier routes reproduced all 2,880 earlier responses.">
</picture>

Restoring the earlier skills recovered all 100 broken answers. It also restored the 148 original mistakes. **You can keep both versions and measure the tradeoff.** Automatically picking the better answer for every request remains open.

## Does recursive practice help?

**What about learning the next skill?** The 9.1 experiment tested whether experience compounds across lessons.

On a controlled preference task, SmolLM2-360M solved **57/96** complete families with adaptive rehearsal, **45/96** with inherited weights alone and **24/96** starting from the first skill. One family means twelve correct answers across changed wording, distractions, reversals and conflicting records.

Qwen2.5-0.5B solved **65/96**, **66/96** and **66/96** respectively. Across both models, the advantage over the first skill shrank later in the course. In the 9.0 Git study, using both prior weights and past repair decisions solved 20/192 later pairs versus 36/192 with weights alone. **Verified practice can improve a specific skill. We haven't established that each new skill makes the next one easier to learn.**

[9.1 study and costs](docs/MASTERY91_RESULTS.md) · [Try the settings assistant](examples/mastery91/README.md) · [9.0 Git study](docs/RUNTIME_RESULTS.md) · [Earlier experiments](COOKBOOK.md#does-recursive-practice-help)

[Safety and disclosure](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
