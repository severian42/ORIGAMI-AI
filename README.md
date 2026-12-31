<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI · Bounded RSI for local LLMs · PyTorch and MLX">
</picture>

# ORIGAMI · Bounded RSI for local models

**Teach your local model a new trick. Find out which old tricks it forgot. Keep the version that passed.**

ORIGAMI is a Python library for local PyTorch and Apple MLX models. Its learning engine, **Evolve**, runs bounded recursive self-improvement. The model practices, a checker you trust grades its attempts, and verified corrections can become training examples. A retained update starts the next round. Your base model stays intact.

Imagine adding “move my reminder to Friday” to an assistant that already handles calendars. You want the new command to work. You also want “what’s on Friday?” to stay a read-only request. Evolve tracks both answers, even when the average score goes up.

[**Try the demo**](#try-it-without-a-model) · [**Train locally**](#train-your-first-adapter) · [**New in 11.6**](#when-should-a-rule-apply) · [**Developer guide**](docs/DEVELOPER_GUIDE.md) · [**For coding agents**](llms.txt)

```bash
python -m pip install --upgrade origami-local==11.6.0
origami evolve demo
```

### When should a rule apply?

Two customer reports used to match on the first column. Someone swapped the columns in the new export. Does “use the same field” mean the first position or the information that moved? A single correct match can hide a wrong assumption.

With **11.6**, you can change the layout, reverse the request and swap the answer order independently. Check every answer against a trusted source. Then teach a small [relational policy](docs/RELATIONAL_POLICY.md) when to apply, invert, combine or skip a change inside a frozen model.

~~~sh
# From the unpacked example archive, with the base package installed
python examples/relational_policy.py
~~~

The [offline example](https://github.com/severian42/ORIGAMI-AI/blob/v11.6.0/examples/relational_policy.py) uses artificial vectors. Get the scripts in the [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip). Look for `Channel -2`, the combination that never appeared in practice, and `suppress`, where the state stays untouched.

| What you want to check | Start here |
|---|---|
| Can a model still solve the task after you remove a helpful hint? | [Compare strategies](docs/HARNESS.md) and [measure what changed](docs/CONTRAST.md) |
| Which example would distinguish two plausible rules? | [Discover a lesson](docs/LESSON_DISCOVERY.md) and [verify its consequences](docs/VERIFIED_OUTCOMES.md) |
| Can a frozen model use the rule on a new input? | [Fit a transformation](docs/RELATIONAL_TRANSFORM.md) and [test when to use it](docs/RELATIONAL_POLICY.md) |

**What happened on local models?** LFM3 and SmolLM3 each got all eight variants right on 27 of 32 pages for a combination held out of teaching. Both left all 256 unrelated comparisons untouched. They also broke 13 and 62 previously correct answers on active requests. These are [custom one-token tests on real table rows](docs/RELATIONAL_POLICY.md). The controls are opt-in.

### Bring your own task

**Which date is 07/05?** One supplier means May 7. Another means July 5. A useful thing to remember is **which question disambiguates the date**. Check how each supplier printed a known February date, then independently verify the result against a ledger.

The [task guide](docs/TASKS.md) shows how to apply the same Evolve workflow to support tickets, structured extraction, inventory checks and code. Connect a local model or a Python function, choose what it can see and provide a checker. Score a held-out split, remember verified practice answers or prepare examples for a separate training run.

**Upgrading from 11.4?** If your prediction or observation callbacks reused lists, earlier readings could change silently. Version 11.5.0 snapshots them on return. [Recheck affected runs](docs/TASKS.md#input-isolation) before using them for training.

[Run the offline walkthrough](examples/verified_tasks.py) from the [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip), or [use your own MLX or PyTorch model](examples/model_tasks.py). The walkthrough verifies opposite date conventions and prepares a returns training job without starting training.

~~~sh
python examples/verified_tasks.py
~~~

**[Blind predictions and coverage](docs/TASKS.md#blind-predictions-and-candidate-coverage)**

What if the right warehouse never made the model's shortlist? Two depots share a label color. The [parcel demo](examples/blind_tasks.py) checks the dispatch stamp to tell them apart. Run `python examples/blind_tasks.py` from the same archive.

- Freeze predictions with `task.propose()`. Grade them later against a separate manifest with `task.grade()`.
- See which depots the model missed entirely. Use `expand` to check alternatives from a catalog you supply.
- Use [`task.ranked()`](docs/TASKS.md#count-one-model-response-with-several-choices) to count one model response that contains several candidates. Track model calls and extra lookups separately.

### Find the missing test

A billing job totals entries in groups of three. Every example has three entries. Two programs pass. **What happens when the last group has only one entry?**

1. [Investigator](docs/INVESTIGATOR.md) finds a small input where the proposed rules disagree. Try `origami investigate demo` offline.
2. Your application asks the old system for that result. If the evidence is ambiguous, the investigation can stop without choosing a rule.
3. [Coding Engineer](docs/CODING_ENGINEER.md) can keep the verified program and the useful test separately. For a new customer, reuse the test and check the answer again.

```python
from origami import Evolve

engineer = Evolve.engineer("experience.sqlite", scope="billing/v1")
print(engineer.progress())
```

Run `python examples/coding_engineer.py` from the [matching source archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip) to see the [complete example](examples/coding_engineer.py). It uses a closed set of reviewed functions. In your own app, supply a model, an isolated execution environment and independent checks. The library stores source as data.

### Evolve 11.3 and NEXUS

**Did the model learn the rule, or just one way of asking?** A ticket expires at the end of Friday. Friday admission should work however the customer asks. Saturday admission should fail. Offer NEXUS several ways of expressing the same event. It picks which events to check, adjusts the existing decision and tests it on other tickets in new wording. One forgotten answer can block deployment.

[Try grouped review](docs/INVARIANT113.md) · [See what transferred](docs/INVARIANT113_RESULTS.md) · [Reproduce the study](examples/invariant113/README.md)

Run `python examples/invariant113/demo.py` from the matching source archive. The simulated example passes. On the real study, Inkling gained one complete pair and Qwen3-4B broke even. Both kept earlier calibration successes, but neither met the full export criteria.

#### Select individual questions with Evolve 11.2

**If you could check only eight answers, which would you pick?** Evolve can search a batch for cases where a new skill changes the model’s decision. It estimates which checks would affect other requests, asks your application for a verdict and protects previously verified decisions while updating the shared correction.

[Try the eight-check workflow](docs/ACTIVE112.md) · [Read the two-model results](docs/ACTIVE112_RESULTS.md) · [Reproduce](examples/active112/README.md)

Run `python examples/active112/demo.py` from the matching source archive. The controlled example succeeds. Both real-model candidates failed independent qualification, so discovery remains opt-in.

#### Calibrate the strength of an update

**When does a useful correction go too far?** A shared update fixed 11 Inkling answers and broke seven. Evolve found a range of strengths that kept all 11 fixes and removed all seven regressions on those reviewed cases. A fresh test still found errors. Evolve blocked the export.

[Inspect one decision](docs/ISOLATION111.md) · [See what transferred to Qwen3-4B](docs/ISOLATION111_RESULTS.md) · [Recheck the counts](examples/isolation111/README.md)

Run `python examples/isolation111/demo.py` from the matching source archive to see a successful repair, a saved receiver and rollback. The demo uses a transparent simulated sensor.

#### Learn a decision with NEXUS

**Can yesterday’s lesson help with tomorrow’s question?** NEXUS tests that on a local language model. Give it a pair of real decisions and a way to check them. It reads the model’s hidden state, learns a small correction shared across tasks and checks which old answers changed. A second test with fresh requests controls export.

Both candidate receivers stayed off the deployment path. Neither model demonstrated compounding improvement across the full experiment.

~~~bash
# From the unpacked source archive after installing origami-local
python examples/nexus11/demo.py
~~~

[Use a local model and SQLite](docs/NEXUS11.md) · [Inspect the results and limits](docs/NEXUS11_RESULTS.md) · [Reproduce the study](examples/nexus11/README.md)

NEXUS handles verified yes/no decisions. For generative adapters use the Evolve training workflow below.

**Why use Evolve alongside LoRA?** LoRA gives you a small, trainable change to a model. Evolve helps decide which mistakes deserve practice, which version to keep, and whether the change broke something worth protecting.

## Two ways to add a skill

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/two-paths-mobile.svg">
  <img src="docs/art/two-paths.svg" width="100%" alt="Qwen3-4B assistant, 10.2 study. Starting score 193 of 224. Fast memory corrected 24 errors, relational rehearsal corrected 26. Both kept 189 earlier successes.">
</picture>

| What you need | What to use | What stays at inference |
| --- | --- | --- |
| “Handle these verified commands now.” | [Fast memory](docs/HOMEOSTASIS102.md) · `run.remember()` | The parent adapter and a private table of examples |
| “Can one adapter learn the command?” | [Relational rehearsal](docs/ADAPTIVE_CONSOLIDATION.md) · `run.consolidate()` | One qualified adapter, with memory disconnected |
| “Choose for me within my limits.” | [Automatic mode](docs/HOMEOSTASIS102.md#choose-the-behavior-you-want) · `run.homeostasis(..., strategy="auto")` | The approved successor, approved memory with its parent, or the unchanged parent |

**What worked on Qwen3-4B?** In the 10.2 study, fast memory fixed 24 mistakes without an optimizer step. One adapter fixed 26 and worked after memory was removed. Both kept every one of the 189 correct answers on six earlier tasks. The strict controller reversed every update. These were separate paths on a small, controlled test. [Check the scores and costs](docs/HOMEOSTASIS102_RESULTS.md).

**What worked on a much smaller model?** Starting with eight labeled incident alerts, verified practice got **128/128** unfamiliar alerts right in two runs on SmolLM2-135M. [Compare the training recipes](#what-did-practice-buy-us).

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

## Track a skill while the model learns

**Checkpoint review · Receiver-Verified Relational Equivalence**

Your assistant now adds a space before `/>` in a valid SVG rectangle. Did it forget how to draw? Now it calls `calendar.update()` when someone asks to see Friday’s meetings. Same question, very different stakes.

Evolve checks the answers your application can actually use. It follows the same requests through training, spends a small generation budget on likely mistakes and keeps the previous adapter if an independent check fails.

For training, install `origami-local[apple]==11.6.0` or `origami-local[hf]==11.6.0`. Try `python examples/equivalence105/demo.py` without model weights. With a verified parent and [aligned panels](docs/EQUIVALENCE105.md), use the selector during training.

~~~python
from origami.unified import ReceiverVerification

result = run.consolidate(**panels, parent=parent, windows=ReceiverVerification())
print(result.selected_step, result.passed)
for row in result.equivalence_history():
    if row["selected"]:
        print(row["checked"], row["equivalent"], row["old_lost"])
result.write_report("capability-review.html")
~~~

**What the checks caught.** Two adjacent Qwen3-4B checkpoints answered 112 development and audit requests identically. On a separate shopping request, one showed the list when it needed to add an item. The transfer check caught the mistake and blocked the update. Across 24 distinct nominees, receiver checks cleared 48 false alarms and caught all 11 observed losses on two repeated requests.

**Which version actually learned?** The strongest qualified update used Evolve’s training-loss nominations. It went from 217 to 260 correct answers out of 280, including 37 new reminders, and kept all 217 earlier successes. The receiver selector qualified zero of three updates. Use it to investigate changes and keep independent checks in place.

[How it works](docs/EQUIVALENCE105.md) · [Qwen3-4B results and costs](docs/EQUIVALENCE105_RESULTS.md) · [Reproduce the comparison](examples/equivalence105/README.md) · [Original 10.4 tracker](docs/TRACKING104.md)

## When should I save the model?

The best version might be the one you almost trained past. **Adaptive Consolidation Windows** can keep an intermediate adapter, finish the epoch and check that earlier version without running extra training batches.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/window-trace-mobile.svg">
  <img src="docs/art/window-trace.svg" width="100%" alt="A real Qwen3-4B training trace. Evolve saved step 11, resumed at step 12 and eventually blocked the candidate after a failed transfer check.">
</picture>

Already have a [completed course and verified shared adapter](docs/ADAPTIVE_CONSOLIDATION.md)? Add one option to the consolidation call.

~~~python
from origami.unified import ConsolidationWindows

result = run.consolidate(
    **panels,                        # teach, development, audit, transfer, protected
    parent=(folder, manifest_sha256),
    windows=ConsolidationWindows(),
)
print(result.selected_step, result.passed)
print(result.window_history())
result.write_report("checkpoint-review.html")
~~~

In the example above, the candidate scored **41/42** on the audit and still failed a reworded to-do request. Evolve blocked export. `selected_step` tells you which version it tested. `passed` tells you whether you can save it.

[Use the checkpoint API](docs/WINDOWS103.md) · [Check the equal-budget results](docs/WINDOWS103_RESULTS.md) · [Reproduce the comparison](examples/windows103/README.md)

### Why track individual answers?

On a different shuffle, Evolve caught step 19 between two routine checkpoints. After reloading the adapter **without memory**, Qwen3-4B got **33/40 reminder requests right, up from 4/40**. The calendar score looked unchanged. Look at the two requests that switched.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/calendar-swap-mobile.svg">
  <img src="docs/art/calendar-swap.svg" width="100%" alt="Calendar stayed at 36 of 40. One cancellation was fixed while a previously correct appointment lookup was misclassified as an edit.">
</picture>

The independent panel exposed a regression after the internal checks passed. Across three shuffles, adaptive windows and lowest training loss picked the same sole approved version. Fixed epoch checks approved none. **Use windows to find candidates. Keep your own regression tests.** We saw no reliable win over ordinary rehearsal.

<details>
<summary><strong>Where was the better checkpoint?</strong> See the ten-step replay.</summary>

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/missed-window-mobile.svg">
  <img src="docs/art/missed-window.svg" width="100%" alt="Additional Qwen3-4B replay. The nominated step 19 lost one earlier answer. Steps 20, 21 and 22 kept all 222. Step 24 lost one and step 36 lost four.">
</picture>

When we replayed the same training run, steps 20–22 kept all 222 previously correct responses. At step 22 the model answered **268/280** requests correctly. The automatic selectors both missed it. This extra investigation reused the evaluation panel and could never promote a different checkpoint. [Inspect the trace and its limits](docs/WINDOWS103_RESULTS.md#the-window-both-selectors-missed).

</details>

With a checkout, run `python examples/windows103/recount.py` to [check the arithmetic](benchmarks/windows103.json) without installing a model.

<details>
<summary>How did the earlier shared-adapter studies turn out?</summary>

In a separate six-task Qwen3-4B study, one adapter answered **232/240** requests correctly and kept **155/155** previously correct answers from four named skills. The strongest control got 231/240. No approach passed both consecutive updates. [Results and costs](docs/CONSOLIDATION_RESULTS.md).

In an earlier seven-lesson course, the unchanged model solved **24/84** pairs. Approved skills with frozen fallback solved **58/84**. The independently supervised version solved **63/84**. Starting each recursive lesson fresh tied inheritance. [See exactly what survived](docs/PROGRESSIVE.md).

</details>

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

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/verified-practice-mobile.svg">
  <img src="docs/art/verified-practice.svg" width="100%" alt="SmolLM2-135M answered both sides of 51 and 20 of 64 alert pairs with examples alone. Verified practice brought both runs to 64 of 64 at the same 72 optimizer updates.">
</picture>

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
| Keep an earlier version of a shared adapter | [Checkpoint guide](docs/WINDOWS103.md) · [Experiment](examples/windows103/README.md) |
| Train the alert example with one command after installation | [Bundled exercise](COOKBOOK.md#train-your-first-adapter) |
| Build a local assistant with several removable skills | [Forge walkthrough](#train-your-first-adapter) |
| Use my own examples, checker or Hugging Face dataset | [Compile a course](docs/RUNTIME.md#bring-application-data) · [Prepare a dataset](docs/LESSONS.md) |
| Inspect or steer a frozen model during inference | [Direction lab](docs/START.md#install-and-open-the-workbench) · [Frozen model examples](COOKBOOK.md#look-inside-a-frozen-model) |
| Build a small independent decision tool | [Compiler and custom workflows](docs/DEVELOPER_GUIDE.md) |
| Connect an agent or integrate ORIGAMI into an app | [Agent instructions](llms.txt) · [API](docs/API.md) · [Python signatures](docs/SYMBOLS.md) |

**Version 11.6.0** · The [package](https://pypi.org/project/origami-local/) includes the CLI, Workbench and unified learning runtime. [Environment setup and troubleshooting](docs/START.md).

**Also available** · [Relational Mastery Verification](docs/MASTERY91.md) checks whether a decision survives rewording, reverses when it should and follows the right instruction when records conflict. Run `origami runtime init mastery.json --mastery` to create an editable example in a new directory. The checks are opt-in. Existing courses keep their original settings.

**Can my app actually use every field?** Run `origami runtime ready --run ./learning --require print --require courier`. A passing audit can include rejected lessons. A missing route makes this check exit 2. [Try the two-skill print shop](docs/READINESS.md) with a local model, separate unfamiliar requests and an offline report. Everything in the walkthrough comes with the Python package.

## Train your first adapter

**Already installed the package?** [Train a print shop assistant](docs/READINESS.md#1-start-with-the-installed-package) and [guard two fields in Python](docs/READINESS.md#6-guard-two-fields-in-python) without a checkout. The `deployment` section comes first in the CLI report. A fixed-label reader can confidently choose the wrong label on unknown inputs. Check those cases separately before letting a draft leave the app.

Let's give a local coding assistant a small, checkable job. **Forge** translates “show the patch for this file” into a proposed `.gitattributes` line. It can check Git's interpretation without editing your project.

Download the [matching example source](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip), unpack it and open the top-level directory. You'll need Git and a supported local checkpoint such as Qwen2.5-0.5B or SmolLM2-360M. Choose one backend in your virtual environment.

```bash
python -m pip install 'origami-local[apple]==11.6.0'   # Apple Silicon / MLX
# python -m pip install 'origami-local[hf]==11.6.0'    # PyTorch / Transformers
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
