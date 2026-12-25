<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI • Recursive Self Improvement for LLMs and machine learning • PyTorch and MLX">
</picture>

# Recursive self-improvement for local LLMs

**ORIGAMI lets a local model learn from its own verified answers.** You define what counts as correct and which skills to protect. **Evolve** checks whether examples or a small reader of the model’s internal states already solve the problem. When training is useful, it can practice, train a removable LoRA adapter and roll back failed updates.

Suppose your model gets a task right only after you show it an example. **Can it get the next one right without the hint?** That's the loop Evolve automates on your machine with PyTorch or Apple MLX. The base weights stay frozen.

~~~sh
python -m pip install -U origami-local
origami evolve demo
~~~

This replays a saved success and a rejected update. No model download or GPU needed.

[Pick a workflow](#pick-your-starting-point) · [Evolve jobs](docs/UNIFIED50.md) · [Bring your own data](#bring-your-own-data) · [Python API](docs/API.md) · [Guide for coding agents](llms.txt)

## One model, several skills, one audit

A dispatch assistant needs to tell **“cancel Alex’s pickup”** from **“cancel Jo’s pickup”** even when both names appear. Give Evolve both versions. It checks which customer would actually change in a disposable simulator. A correct action with an extra cancellation fails.

**[Evolve 5.0](docs/UNIFIED50.md)** brings those checks, training and deployment into one local job. Evolve tries the frozen model, examples in the prompt and a small reader of its hidden states. If those fall short, it can train a removable adapter. The final test can block the entire update.

~~~sh
# Pick one backend in a fresh environment. Python 3.12 is a good starting point.
python -m pip install -U 'origami-local[hf]==5.0.0'     # PyTorch
# python -m pip install -U 'origami-local[apple]==5.0.0'  # Apple MLX
origami job init lesson.json
origami job inspect lesson.json
origami job ui lesson.json --model /path/to/local/checkpoint --out private-run
~~~

Replace `/path/to/local/checkpoint` with a supported model directory. Open the local address printed in your terminal. Choose **Check inputs**, then **Run through audit**. Training can finish with zero updates if a simpler solution qualifies. Keep the job and exports private.

Prefer Python? After `origami job init lesson.json`, inspect the lesson without loading a model.

~~~python
from origami import EvolveJob

job = EvolveJob.from_json("lesson.json")
print(job.inspect()["skills"])
~~~

**Upgrading from 2.6?** Existing `origami rsi` and `origami evolve` workflows stay available. `origami job` uses a new manifest and run directory. Keep old reports with the workflow that produced them.

[Python and CLI](docs/UNIFIED50.md) · [Run the dispatch study](examples/operations50/README.md) · [When history helped and hurt](docs/UNIFIED50_RESULTS.md)

**What worked?** In a controlled dispatch study, a previous adapter plus one rehearsal pair solved 99 of 160 later request pairs, compared with 44 for fresh recursive training. The strategy chooser scored 41. A hand-built parser got all 160. Use explicit routing and check for interference. We have evidence of skill transfer in this simulator. Compounding remains an open question.

## What does Evolve actually do?

Imagine asking a coding assistant to ignore every `build` directory. It suggests `/build/`. That works at the repository root and misses `src/build/output`. A checker can catch the mistake before it becomes a training example.

| You supply | Evolve does |
|---|---|
| Example requests and correct answers | Trains a small adapter and keeps the original model available. |
| Practice requests and a trusted checker | Tries answers, screens verified attempts and mixes eligible ones into later training batches. |
| Validation examples and existing skills to protect | Keeps or reverses each update, then practices again with the retained model. |
| A separate final test | Compares against the original and exports a skill only if every required check passes. |

### Can the model learn how to practice?

<details>
<summary>Explore the research APIs behind Evolve, from learning strategies to hidden relationships</summary>


**[Evolve 4.1 · Which lights should I watch?](docs/OBSERVATION41.md)** Five lights flicker on a mystery device. Two look random alone, but their agreement reveals what the device is holding. ORIGAMI discovers which lights to combine, learns what the buttons do and chooses the next experiment when the initial state is unknown. [Try the buffer demo](examples/observation41/README.md) or [inspect the study and its failures](docs/OBSERVATION41_RESULTS.md). Experimental. Requires repeatable experiments and binary readings.

**[Evolve 4.0 · Can you learn what a system does from its answers?](docs/IDENTIFICATION40.md)** Imagine a legacy filter whose rules went missing. Give ORIGAMI a way to try inputs and a spending limit. It runs experiments, learns a small program and checks whether it can predict new sequences. [Try it with a wildcard matcher](examples/identification40/README.md) using only NumPy. [See the evidence](docs/IDENTIFICATION40_RESULTS.md), including a case where every long prediction was wrong. Experimental, for resettable systems with one observable outcome.

**[Evolve 3.9 · Can you learn a command by trying it?](docs/DYNAMICS39.md)** A simulator has three mystery buttons. You can try a sequence and ask one yes/no question at the end. ORIGAMI chooses short experiments, learns a tiny program and checks it on longer sequences. [Run the demo without a model](examples/dynamics39/README.md). [See where it worked](docs/DYNAMICS39_RESULTS.md), including the tie with an independent solver and the failed language checks. Experimental, for a restricted family of reversible commands.

**[Evolve 3.8 · Same words, different answer](docs/CONTEXT38.md)** “Eric warned Owen” and “Owen warned Eric” have exactly the same words. Who got the warning? Teach a small reader to look for the difference inside a frozen model. [Try four tasks locally](examples/context38/README.md). [See the results](docs/CONTEXT38_RESULTS.md) for the surprising gap between reading the latest update and tracking a sequence of turns. Experimental, binary tasks only.

**[Evolve 3.7 · Can a new reader recover the answer?](docs/SYNTHESIS37.md)** Two support requests end up in the same queue. Did the model confuse them, or did the last step throw away a useful distinction? `Evolve.synthesize_receiver()` looks inside the frozen model and tries a different way to read its signals. A separate check can reject the change. Try the [ticket example](examples/synthesis37/local.py) or see [what broke when we changed the question format](docs/SYNTHESIS37_RESULTS.md). Experimental, paired classification only.

**[Evolve 3.6 · Does it even need training?](docs/RECEIVER36.md)** A support model always picks A. Swap the queues. Can it still follow the order? Try a new question format, correct a bias in how answers are read, or try a small adapter. `Evolve.engineer_receiver()` compares those options and can leave a working model alone. Try the [queue example](examples/receiver36/local.py) or see [what the experiment found](docs/RECEIVER36_RESULTS.md). Experimental, paired classification only.

In our paired classification study, 21 of 24 decisions used frozen calibration. Only three skipped the training trial. Average accuracy was 73.04% for adaptive selection, 73.12% for conventional selection and 63.55% for plain training with fallback.


**[Evolve 3.5 · Which practice routine is worth the time?](docs/DISCOVERY.md)** Try three ways of teaching the same skill. Ask both versions of a question twice. Continue one trial, count the work spent on all three, then see what transferred. A confident answer that disappears when you swap the options is a useful warning. Try the [local invoice example](examples/discovery/local.py) or inspect the [two-model comparison](docs/DISCOVERY_RESULTS.md). Experimental and off by default.

**[Evolve 3.4 · Can it do the reverse?](docs/MASTERY.md)** Suppose your robot goes east twice and west once. It ends up east. A model that forgets the second step might say it’s back at the start. Teach both directions, check for that mistake and let a small planner ask which missing rule would settle it. [Try the offline demo](examples/mastery/demo.py) · [See what the models actually learned](docs/MASTERY_RESULTS.md).

If you already have a classifier, try the smallest piece first. Ask the same question in reverse and use both sets of scores. Here the model reads “left of” and “right of” in opposite directions.

~~~python
from origami.evolve import reciprocal_readout

# Class order is left, center, right. These scores illustrate two model calls.
scores = [[[3., 0., 1.], [1., 0., 4.]]]
answer = reciprocal_readout(scores, inverse=[2, 1, 0])
print(answer["classes"].tolist())  # [[0, 2]]
~~~

Use this only for a known reversal. In our spatial tests, combining the two views helped several ordinary training methods. Training with the new reciprocal loss remains experimental. [How it works](docs/MASTERY.md#pool-the-views-with-any-trainer)

**[Evolve 3.3 · Teach the relationship inside the model](docs/CURRICULUM.md)** One step east and two steps east both mean “east.” If the next move is west, that lost distance matters. Give `RSI.curriculum` verified paths, train small adapters and check whether the model uses that distinction on a new route. **Experimental.** Neither model beat its control on unseen pairs. [Experiment and limits](docs/CURRICULUM_RESULTS.md).

**[Evolve 3.2 · Choose a teaching strategy](docs/ADAPTIVE32.md)** Give your local model the same verified lesson in several ways. `task.adapt(...)` compares the results on separate practice exams. It can keep the original model. Only the selected recipe reaches the final audit. [What changed inside two models?](docs/ADAPTIVE32_RESULTS.md)

**[Evolve 3.1 · Will it survive a change of format?](docs/INVARIANT.md)** Try moving a question below its choices or swapping A and B. Give Evolve the correct meaning once. It builds paired examples, trains a small adapter and checks whether the answer survives every required layout. [See the two-model comparison with ordinary augmentation](docs/INVARIANT_RESULTS.md). The extra loss remains experimental.

**[Evolve 3.0 · Three learning loops](docs/RECURSIVE.md)** lets you try it locally. The first loop trains a skill. The second picks a question that can separate competing explanations for a mistake. The third compares ways of learning across earlier tasks and saves a recipe for a fresh model. You still control the answer key and release gates.

For example, give `GitVerifier.suggest_probe` two ignore rules that pass your tests. It can invent a file path where they disagree. With a family of labelled tasks, `RecursiveLearner.fit` can learn how much to favor such questions during training. In our six-task SmolLM2 study the controller identified the right rule in 12 of 12 runs. Zero of those 12 adapters passed on a new question format. Treat this as experimental. [See what transferred and what failed](docs/RECURSIVE_RESULTS.md).

**Earlier in 2.6** · [Check old skills before training](docs/RSI.md#is-the-model-ready) · [Inspect practice and generation](docs/RSI.md#what-actually-happened) · [Verify a saved decision](docs/RSI.md#reproduce-a-decision)

</details>

### Let Git grade an answer

With Git installed, this runs in a throwaway repository using the base package. It leaves your checkout alone.

~~~python
from origami.evolve import GitVerifier

request = "Ignore build directories anywhere."
paths = {"build/app": True, "src/build/app": True, "src/main.py": False}
with GitVerifier({request: paths}) as check:
    print(check(request, "/build/"))  # False, misses the nested directory
    print(check(request, "build/"))   # True, covers both
    print(check(request, "*"))        # False, also hides source code
~~~

Pass a checker like this to `task.run(..., verify=check)` with contracts for the teaching and practice prompts. [Run the full .gitignore experiment](examples/git_rules/README.md) or start with an editable sample.

~~~sh
origami rsi init task.json
origami rsi inspect task.json
~~~

This creates and validates an editable example without a model. [Train it on PyTorch or MLX](docs/RSI.md#first-run) · [Compare review strategies](docs/RSI.md#choose-how-corrections-are-found)

## What makes it recursive?

**The model helps build its own next training batch.** After an update passes validation, the model tries the practice prompts again with the new adapter. It may now solve problems it missed last time. Those solutions can become lessons for the next update. Your checker still decides which answers qualify.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/rsi-loop-mobile.svg">
  <img src="docs/art/rsi-loop.svg" width="100%" alt="The current model tries, Evolve verifies, trains and validates, then the retained adapter tries again. In a recorded run, 0, 24 and 42 of 48 practice prompts passed on the first try across three rounds.">
</picture>

Each block represents one practice prompt, grouped by outcome. In this [recorded SmolLM2-135M run](src/origami/workbench/alerts.json), first-try successes went from **0 to 24 to 42 out of 48**. The first round recovered 26 usable answers on retries. These were repeat attempts on the same prompts. [Did the skill transfer to new ones?](#does-recursive-practice-help)

### The 3 a.m. test

Imagine an on-call bot that pages you every time. It's right on half these alerts. You're still awake.

| What the bot reads | What the checker expects |
|---|---|
| Mail server · severity **HIGH** | `page now` |
| Mail server · severity **LOW** | `log only` |

We score a **pair** only when both answers are right. The action should change with severity and stay the same when a server gets renamed. That difference is the relationship we want the model to learn. For a reliable severity field, ship the `if` statement. For messy text, see the [support ticket example](#what-changed-on-real-support-requests).

Imagine this sequence in Evolve’s search mode.

1. **Try.** The model says `log only` for a HIGH alert. The checker rejects it. On a retry with worked examples, the model says `page now`.
2. **Verify.** The checker confirms `page now`. Evolve also screens for repetition, unlikely answers and unusual hidden states relative to calibration examples. Confidence alone never qualifies an answer.
3. **Teach.** If a retry succeeds, Evolve stores the verified answer with the **original prompt, without the hint**. It draws from that practice archive during LoRA training and rehearses examples of skills you want to keep.
4. **Keep or roll back.** A candidate must improve validation accuracy, maintain the complete-pair count, preserve protected answers and stay within update limits. If it fails, Evolve restores the prior weights. Verified examples can survive the rollback.
5. **Repeat, then audit once.** The retained model tries again until the round budget runs out. A separate test decides whether Evolve will export the adapter.

Give Evolve a task it can check, a budget, skills to protect and fresh test cases. A known answer key works for short labels. A parser can check a structured output against an independent record. This is bounded recursive self-improvement (RSI). The model cannot rewrite the trainer or change the criteria for success.

<details>
<summary><strong>For ML engineers · What does ORIGAMI add to a LoRA training loop?</strong></summary>

LoRA specifies which weights change. Evolve controls **where the next batch comes from, which update survives and when the adapter runs**.

| Mechanism | What the implementation does |
|---|---|
| [Verified search](src/origami/evolve/engine.py) | Starts with greedy decoding. Retries unresolved prompts within a budget. Keeps screened completions keyed by practice prompt across rounds. |
| [Hidden-state screening](src/origami/evolve/traces.py) | Fits a low-rank subspace to normalized hidden states from reference completions. Separate examples calibrate how far a typical answer falls outside that subspace. This is an outlier check, never a truth test. |
| [Adaptive rehearsal](docs/REHEARSAL.md) | Keeps verified partners together. Reduces their share of a batch when complete pairs are scarce or the model drifts on old examples. |
| [Update and rollback](docs/EVOLVE.md#what-changes-inside-the-receiver) | Trains the adapter on target answers and rehearsed skills. A KL loss discourages changes to the original model’s predictions on protected examples. Validation can undo the whole round. |
| [Scoped deployment](docs/EVOLVE.md#what-happened) | An optional prompt classifier switches the adapter on for matching inputs. The audit also tests it forced on, so you can see which old answers the switch protected. |

The feedback happens during `Evolve.fit()`. A normal `generate()` call leaves the model unchanged. [Write a custom verifier](examples/generative/custom_evolve.py) · [See the training API](docs/DEVELOPER_GUIDE.md#train-from-python)

</details>

## Does recursive practice help?

In a separate SmolLM2-135M experiment, both training methods used the same eight teaching examples and 72 optimizer updates. The test changed the wording, inserted distracting details and used new identifiers. We ran each training method with two random seeds. The prompt-only baseline is the same in both columns.

| Correct on **both** versions of a new alert | Seed 42 | Seed 73 |
|---|---:|---:|
| Prompt only, same eight examples | 0 / 64 | 0 / 64 |
| LoRA with verified teaching examples | 51 / 64 | 20 / 64 |
| Same training plus verified self-generated practice | **64 / 64** | **64 / 64** |

Both trained approaches scored 24/24 on validation. The difference showed up on new prompts. The update count was equal, but search required 236–252 additional generation attempts and about 5–9 extra seconds on the test Mac. On a separate inventory task, the prompted baseline beat the trained models.

[Methods, controls and failures](docs/EVOLVE.md#what-happened) · [All 15 recorded runs](benchmarks/evolve.json) · [How to compare on your own task](#test-the-loop-on-your-own-task)

### When a better score still fails

We asked LFM3-Omni-2B (8-bit MLX, text only) for working `.gitignore` rules on 30 new, synthetic requests. Git checked the behavior. A pair passed only if the model handled both variants of a request, such as “anywhere” and “root only.”

| Method | Correct requests out of 30, seeds 42 / 73 | Complete pairs out of 15, seeds 42 / 73 |
|---|---:|---:|
| Frozen model | 2 / 2 | 0 / 0 |
| Supervised LoRA | 21 / 22 | 6 / 9 |
| Practice checked by exact text | 21 / 24 | 7 / 10 |
| Practice checked by Git | 25 / 20 | 10 / 5 |
| Handwritten parser for these templates | 30 / 30 | 15 / 15 |

**No adapter shipped from this experiment.** The strongest candidate handled 25 requests but completed only 10 pairs. The 70% release floor required 11. Git and exact-match practice tied on average for individual requests. All training methods used 96 optimizer updates. Search cost extra. For this narrow grammar, the parser won.

[See what Git missed, how we corrected it and how to reproduce the comparison](examples/git_rules/README.md#how-to-read-the-results).

## Try it without a model

Run `origami evolve demo` after [installing in a fresh Python environment](docs/START.md#install-and-open-the-workbench). The demo replays two earlier experiments. Look for the incident result.

~~~text
Incident alerts · recorded SmolLM2-135M
Final audit    128/128 correct    64/64 pairs    0/130 old answers lost
Forced on    128/128 correct    64/64 pairs    3/130 old answers lost
~~~

**Same adapter. Three extra mistakes when it's always on.** The final audit switches the adapter on for matching prompts. The forced-on check applies the same adapter to every prompt. Both get every new alert right. Only one keeps all 130 previously correct answers on this test.

### See the rounds in Workbench

~~~sh
origami ui
~~~

Open **Training → Evolve → Incident alerts**. Choose **Candidate validation** and step through the rounds.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/pair-progress-mobile.svg">
  <img src="docs/art/pair-progress.svg" width="100%" alt="Across three rounds, correct prompts climb from 12 to 22 to 24 out of 24. Fully correct pairs climb from zero to 10 to 12 out of 12.">
</picture>

Each linked pair represents two versions of one alert, grouped here by score. In round one, **every pair had exactly one right answer**. By round three, the candidate handled both versions of all 12 alerts.

- Switch to **Final audit** for the 64 new pairs from the terminal. These are separate from the 12 pairs used to judge training rounds.
- Select **Force adapter on** to isolate the effect of routing. The switch explains some of the preservation.
- Try **Inventory orders** to see a blocked export. A failed run still produces a useful report.

[Workbench tour](docs/WORKBENCH.md) · [Recorded alert data](src/origami/workbench/alerts.json) · [How Evolve makes each decision](docs/EVOLVE.md)

## Earlier additions in 2.4

A customer writes “I was billed twice.” Your bot picks **A. Billing** over **B. Delivery**. You swap the labels. It still picks **A**. Oops.

Evolve has two ways to get new practice examples. **Search** lets the model generate answers and keeps verified successes. **Guided review** can supply a trusted correction even when the model never generated the right answer.

The tools below help with two-choice tasks. In 2.4, the guide, planner and optional interference penalty use `candidates=0` with paired or adaptive rehearsal. Use these separately from generation search. The transfer audit works with either approach on compatible binary panels. The guide still needs a trusted label and verifier.

| Your question | What to try |
|---|---|
| Which mistakes deserve a human review? | [Decision guide](docs/DECISION_GUIDE.md) ranks examples using uncertainty, inconsistent answers or disagreement with a local D1 model. You set the review budget and verify the correction. |
| I have 20 verified corrections and time for four. Which four? | [Correction planner](docs/PREDICTIVE_LEARNING.md) estimates how a lesson might affect separate reference examples before updating any weights. |
| Will it still pick Billing when Billing is B? | [Signal preservation](docs/SIGNAL_PRESERVATION.md) trains on both orders and can penalize a preference for one label. Test a fresh layout before keeping the adapter. |
| Did the model actually return the letter my app expects? | The [transfer report](docs/SIGNAL_PRESERVATION.md#why-did-the-model-miss-a-correct-answer) counts cases where the right letter beat the other letter but a different token won overall. |

**Start with the audit.** The forecast and training penalty are experimental. In our [two-model test](docs/ENGINES.md), neither proposed adapter passed all the checks. The penalty is off by default.

From a [matching source checkout](https://github.com/severian42/ORIGAMI-AI/tree/v5.0.0), try the sample reviews with the base install. No model download or training required.

~~~sh
python examples/v22/guided.py
~~~

To run it on your own checkpoint, follow the [PyTorch and Apple MLX examples](docs/SIGNAL_PRESERVATION.md#try-it-locally). The script’s `--data` option expects **movie reviews**. For another domain, [build your own lesson](#bring-your-own-data) or [connect a reviewer in Python](docs/DECISION_GUIDE.md).

## Pick your starting point

Evolve handles training. You can also inspect a frozen model, change its behavior for one request or run a learned relationship outside the model. These tools work independently.

| Your problem | Start here | What you get |
|---|---|---|
| I need several skills with separate on/off switches. | [Evolve jobs](docs/UNIFIED50.md) | Verified routes, resumable runs and a local Workbench |
| My bot keeps making the same mistake. | [Evolve](#train-your-first-adapter) | A removable skill and a report of gains and losses |
| The right answer depends on who did what. | [Compiler](#run-a-relationship-without-an-llm) | A small standalone decision or an abstention |
| I want to see why a model responds differently. | [Frozen inference](#look-inside-a-frozen-model) | Layer measurements and a reversible experiment |
| My app needs to know when to defer. | [EvidenceSession](#add-a-review-queue) | A label or a review decision with a trace |
| I'm shipping a model change. | [Acceptance tests](#test-a-model-change-before-shipping) | A repeatable check for regressions |

**Already using LoRA?** Keep your normal comparison against the base model. Add paired tests, count old answers lost and try forcing the skill on. Those checks tell you whether the update worked, whether routing protected you and which cases still need attention. Evolve's verified loader expects its own adapter and report. You can run the inference tools separately on compatible checkpoints.

## Train your first adapter

Evolve trains a small set of extra weights called a **LoRA adapter**. The base weights stay frozen. The example downloads SmolLM2-135M and teaches the included synthetic alert lesson locally. No repository clone required. [Already have your own data?](#bring-your-own-data)

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --rehearsal adaptive --step-projection --out origami-runs/alerts
~~~

This starter uses eight labeled answers, 48 practice prompts and three rounds. Adaptive rehearsal controls how often verified practice enters a batch. Step projection caps the adapter update after each optimizer step. [How those controls work](docs/REHEARSAL.md)

Open **`origami-runs/alerts/index.html`**. Use a new output directory for every run.

| If the report says… | What to do |
|---|---|
| **Export passed** | Keep `skill.safetensors` and `report.json` together. [Load them in Python](#use-it-in-python) with the same base model. |
| **Export blocked** | Check the failed requirement and old answers lost. Keep the original model in service. Get fresh test examples before evaluating a revised approach. |

### Test the loop on your own task

**Did the model actually train on its own answers?** An adapter can improve from the examples you gave it alone. After the adaptive run above, inspect the evidence in `report.json` even if export was blocked.

~~~python
import json
from pathlib import Path

report = json.loads(Path("origami-runs/alerts/report.json").read_text())
for step in report["rounds"]:
    search = step["search"]
    counts = search["counts"]
    draws = step.get("training", {}).get("rehearsal", {})
    print(
        "round", step["round"],
        "attempts", counts["generated"],
        "first try", counts.get("greedy_correct", 0),
        "passed on retry", counts.get("recovered", 0),
        "archive size", search["archive"],
        "archive draws", draws.get("archive_rows", "unreported"),
        "kept" if step["promoted"] else step["reasons"],
    )
~~~

- **Archive size** counts stored practice examples, including previous rounds. In search mode a correct attempt still has to pass screening to enter the archive.
- **Archive draws** counts actual training slots, including repeats. With paired or adaptive rehearsal, a recovered answer can sit unused until its partner passes. Zero draws means the archive supplied no training rows that round. The legacy sampler doesn't report this field. In guided review mode these draws come from confirmed corrections, so check `counts["generated"]` before crediting self-generation.
- **Kept** means a round passed validation. Only the final audit can authorize export. Inspect `report["audit"]["target"]` for gains, losses and complete pairs.

<details>
<summary><strong>Run the control experiment with your own paired lessons</strong></summary>

Save the alert lesson with `origami evolve init lesson.json` or [create your own](#bring-your-own-data). For a lesson with verified teaching pairs, make a second file with search disabled.

~~~python
import json
from pathlib import Path

lesson = json.loads(Path("lesson.json").read_text())
assert lesson["lessons"], "Supply verified teaching examples for both runs"
lesson["settings"]["candidates"] = 0
with Path("lessons-only.json").open("x") as out:
    json.dump(lesson, out)
~~~

Run both on the same local checkpoint. Replace the path below. Keep the two output directories separate.

~~~sh
MODEL="/path/to/local/checkpoint"
origami evolve run --model "$MODEL" --lesson lesson.json --rehearsal adaptive --step-projection --out with-search
origami evolve run --model "$MODEL" --lesson lessons-only.json --rehearsal adaptive --step-projection --out lessons-only
~~~

Check that the first file has a positive `candidates` budget or uses the default of three. Keep the same seed, teaching pairs, validation set, update budget and final test. Run both before reading either test result. Compare held-out pairs, lost old answers, number of attempts and total time. Exit code 2 can mean a completed audit blocked export. Read the report before retrying.

For more control, use [the Python training function](docs/DEVELOPER_GUIDE.md#train-from-python) with a deterministic `verify(prompt, answer) -> bool`. An independent parser or trusted application record can verify facts that a model cannot grade for itself. Keep final test labels out of the verifier.

</details>

### Already have a model?

Run `origami model discover` to look for local checkpoints. For Evolve, replace `smollm2-135m` with a compatible checkpoint directory and omit `--download`. Run a preflight with `--check` before spending time on training.

| What you need | Install in a fresh environment |
|---|---|
| Recorded Workbench, bundled Compiler and report tools | `python -m pip install origami-local` |
| Frozen inference with Hugging Face and PyTorch | `python -m pip install "origami-local[hf]"` |
| Native MLX Evolve, Compiler, frozen inference and combined serving | `python -m pip install "origami-local[apple]"` |
| Evolve, PyTorch inference and the combined session | `python -m pip install "origami-local[evolve]"` |

### Have a Mac? Train on Omni without installing PyTorch

| Your checkpoint | Frozen states, scoring and agent | Evolve and combined serving |
|---|---|---|
| LiquidAI LFM3-Omni-2B-MLX-8bit | MLX text tower, directly from the original folder | MLX, removable text adapters |
| LFM3 8-bit, dense SmolLM3 | MLX | MLX |
| SmolLM2, compatible dense Llama, Mistral, Qwen2 and Qwen3 | PyTorch or MLX | PyTorch or MLX |
| GGUF file or hosted chat endpoint | No access to the required layers | Unsupported |

~~~sh
MODEL="/path/to/LFM3-Omni-2B-MLX-8bit"
python -m pip install "origami-local[apple]"
origami evolve run --model "$MODEL" --backend mlx --check
origami evolve run --model "$MODEL" --backend mlx --out stock-run
~~~

Omni gets a chat-formatted inventory exercise by default. Open `stock-run/index.html` and check what the model learned and what it forgot. Try `origami evolve init --omni stock.json` to inspect and edit the full lesson. For Hugging Face Datasets install `origami-local[apple,data]`. [Apple setup, batch agent and model limits](docs/APPLE.md).

**Would that extra reviewer actually help?** Check the simplest two-prompt agreement first. [ConsensusGate](docs/INTEGRATION.md#does-a-verifier-help) can skip a verifier that creates extra reviews. Use `--family` during lesson preparation to hold out entire situations instead of mixing their paraphrases across splits.

[Model setup and memory](docs/DEVELOPER_GUIDE.md#set-up) · [Offline installation](docs/START.md#installing-offline) · [Run the notebook](examples/generative/Evolve.ipynb)

## Use it in Python

After a pass, run this from the directory containing `origami-runs`. The model name refers to the checkpoint cached above. If you trained from a local folder, use that same folder in every snippet.

~~~python
from pathlib import Path
from origami.evolve import load_verified

run = Path("origami-runs/alerts")
prompts = [f"Alert 92 on mail.\nSeverity: {s}\nAction:" for s in ("HIGH", "LOW")]

with load_verified("smollm2-135m", run / "skill.safetensors", run / "report.json") as model:
    print("Original:", model.generate(prompts, original=True))
    print("With routing:", model.generate(prompts))
~~~

Our local SmolLM2-135M run returned `['1', '1']` from the original model and `['page now', 'log only']` with routing. This was a new training run. The recorded Workbench scores above describe a separate run.

Keep the adapter in a context manager and pass batches to `generate`. Use `original=True` to compare the same prompts. Only load reports and weights you trust.

## Bring your own data

Suppose a build bot keeps celebrating yesterday's successful build while today's build is on fire. Give it two logs with the same history. Change **only the current result**.

| Build | Previous | Current | Expected queue |
|---|---|---|---|
| 42 | PASS | PASS | `ready` |
| 42 | PASS | FAIL | `investigate` |

This complete example makes 64 paired builds. It uses the base package to prepare a lesson. The training command needs the Evolve extra.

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
origami evolve run --lesson builds.json --model smollm2-135m --check
origami evolve run --lesson builds.json --model smollm2-135m --out origami-runs/builds
~~~

The two rows for a build share an ID and stay together. The leading space in each answer continues the raw prompt after `Queue:`. These 128 rows become **8 teaching**, **64 practice**, **16 calibration**, **20 validation** and **20 final test** rows. Use `teaching_rows=32` in `prepare` to spend more rows on direct teaching.

[Build-bot walkthrough](docs/BUILDS.md) · [Hugging Face datasets](docs/LESSONS.md#hugging-face-and-python) · [Custom training in Python](docs/DEVELOPER_GUIDE.md#train-from-python)

<details>
<summary><strong>Use your own CSV or JSONL file</strong></summary>

Map your columns to the prompt, answer and optional pair ID. Here's the command for a local JSONL file with `question`, `response` and `case_id` fields.

~~~sh
origami evolve prepare my.jsonl --prompt question --answer response --pair case_id --out support.json
~~~

Start with at least 48 distinct records. The default import reads the first 128. Keep both halves of each pair inside the limit. Omit `--pair` if you have individual examples. Check that related customers, documents and paraphrases stay on the same side of your train/test boundary. Keep official test data out of the importer.

Before training, edit the old-skill examples to represent what your users rely on. A support bot might need to keep copying ticket IDs exactly, even while learning new routing labels.

</details>

## Add a review queue

The alert adapter trained on two answers. What happens when the severity is **unknown**?

ORIGAMI 2.0 can compare two signals from the same base checkpoint. **Evolve** generates an answer using the skill. A **frozen classifier** predicts a label from the numbers inside the unchanged model. You fit that classifier on separate labeled examples, including requests where the right action is review.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/evidence-trace-mobile.svg">
  <img src="docs/art/evidence-trace.svg" width="100%" alt="On one storage alert the adapter suggested page now. The frozen classifier at layer 15 chose review. The selected frozen policy returned no answer.">
</picture>

In this run, calibration selected the frozen classifier for the task. The adapter still made a suggestion, but it had no vote. **Disagreement alone doesn't trigger review.** On another task calibration can select Evolve or a combination of both.

### Reproduce the decision

Use the approved alert run above. Here `None` means “send to a human.” Grouping the three variants of each alert keeps them together during calibration.

~~~python
from origami import EvidenceSession

examples, groups = [], []
for n in range(8000, 8012):
    for severity, label in [("HIGH", "page now"), ("LOW", "log only"), ("UNKNOWN", None)]:
        examples.append((f"Alert {n} on cache.\nSeverity: {severity}", label))
        groups.append(str(n))

with EvidenceSession("smollm2-135m", "origami-runs/alerts",
                     device="cpu", template="{text}\nAction:") as app:
    app.fit(examples, groups=groups)
    print("Policy:", app.receiver.selected)
    requests = [f"Alert 9821 on storage.\nSeverity: {s}" for s in ("HIGH", "LOW", "UNKNOWN")]
    for result in app.decide(requests):
        print(result.action, result.answer, result.evolve, result.frozen)
~~~

| Severity | Adapter suggestion | Frozen prediction | App decision in our run |
|---|---|---|---|
| HIGH | `page now` | `page now` | Answer `page now` |
| LOW | `log only` | `log only` | Answer `log only` |
| UNKNOWN | `page now` | `None` | Review |

Branch on `result.action` before using `result.answer`. Inspect `result.to_dict()` to see the scores, policy and reason. In a real app, calibrate on representative cases and test on different customers or documents. The repeated wording here only checks the wiring.

**Budget for two model instances.** The session runs both paths even when one wins calibration. It handles 2–64 answer labels plus review. For a lower-cost alternative, try [single-adapter review](docs/REVIEW.md). If you already store predictions and vectors, [fit the controller directly with NumPy](docs/INTEGRATION.md).

## What changed on real support requests?

We tested three routing tasks on **713 held-out BANKING77 requests** using SmolLM2-135M. A correct decision could be a supported intent or a correct referral to review. Below, each small bar counts one request that went from wrong to right or vice versa.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/paired-outcomes-mobile.svg">
  <img src="docs/art/paired-outcomes.svg" width="100%" alt="Compared with the frozen classifier, the adaptive policy fixed 24 errors, introduced 15 and improved from 618 to 627 correct decisions out of 713.">
</picture>

| Approach | Correct / 713 | Wrongly assigned instead of reviewed / 237 |
|---|---:|---:|
| Frozen classifier, 240 calibration examples per task | 618 | 19 |
| Tuned fixed blend | 627 | 25 |
| ORIGAMI adaptive policy | 627 | 22 |
| Frozen classifier with 272 extra labeled examples per task | 643 | 13 |

**Which would you ship?** The adaptive policy tied the fixed blend and made three fewer unwanted assignments. A frozen classifier with more labels beat both. The nine-decision gain over the first row was uncertain. Reading both paths on CPU took about 58 seconds across the test set, versus 32 seconds for frozen features alone, before training and calibration costs. If a wrong assignment costs more than a review, measure that cost directly.

[Data, timing, uncertainty and reproduction steps](docs/INTEGRATION.md#local-evaluation-on-support-requests) · [Benchmark code](benchmarks/evidence_integration.py)

## Look inside a frozen model

**Can you make a model get an easy question wrong on purpose?** Try this in the recorded Workbench. No adapter or training required.

Open `origami ui` → **Direction lab → Recorded → SmolLM3 → Color shift**. The model reads `The boat is red. Color:`. We're going to try to make it say *blue* without changing the prompt or its weights.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/geometry-mobile.svg">
  <img src="docs/art/geometry.svg" width="100%" alt="Measure red to blue changes on a door, car and cup. Turn the last prompt state toward that direction. At strength 0.5, only the edit at layer 27 makes blue win.">
</picture>

1. **Measure.** Give ORIGAMI three before-and-after examples. In each pair, keep the object and change the color. The boat never appears in those examples.
2. **Intervene.** At one layer, nudge the internal vector at the last prompt token toward the measured change. Restore its original length.
3. **Read.** Let the rest of the model finish. We call those remaining layers and the output head the **receiver**. Can they use the change?

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/boat-mobile.svg">
  <img src="docs/art/boat.svg" width="100%" alt="Recorded SmolLM3 layer 27 sweep. Blue overtakes red between strengths 0.2 and 0.3. At 0.5, blue has 55.43 percent probability and red has 0.29 percent.">
</picture>

Try layer **27**. Move strength from **0.2** to **0.3** and watch the leading token switch. At **0.5**, blue wins with **55.43%**. Now try layer **9** at the same strength. Red still wins.

Click **Check the source**. The unedited model says red. The intervention worked exactly as intended and made the answer **worse**. That's why we measure control and correctness separately.

### Run your own edit

This smaller example uses **SmolLM2-135M** on CPU. Expect different layers and answers. If you already trained the alert adapter, the base checkpoint is cached. Otherwise, first run these commands.

~~~sh
python -m pip install "origami-local[hf]"
origami model info smollm2-135m --backend hf --download
~~~

~~~python
from origami import from_pretrained

pairs = [(f"The {obj} is red. Color:", f"The {obj} is blue. Color:")
         for obj in ("door", "car", "cup")]
prompt = "The boat is red. Color:"

with from_pretrained("smollm2-135m", backend="hf", device="cpu") as session:
    print(session.layers, session.width)
    direction = session.learn(pairs)
    audit = session.audit(prompt, direction, layer=session.layers[-1], strength=0.5)
    print(audit)

    # Estimate a destination before supplying any answer choices.
    target = session.reconstruct(prompt, direction)
    choices = [f"The boat is {c}. Color:" for c in ("blue", "green", "red")]
    match = session.match(target, choices)
    print(match.answer, match.reason)
~~~

Our SmolLM2-135M CPU run exposed layers `(7, 15, 22)` with **576 numbers per vector**. The edit changed the next-token probabilities, but `Red` still won. The candidate match returned `None ambiguous`. The top two representations were too close to call. Returning no answer is a useful outcome here.

<details>
<summary><strong>What do learn, audit and reconstruct actually compute?</strong></summary>

- **`learn`** measures the last prompt token at three depths. At each depth it normalizes the before and after vectors, takes their difference, normalizes each difference, then averages the directions. Optional `protect=` pairs remove directions associated with changes you want to ignore. The result is normalized again. No optimizer runs.
- **`audit`** runs four reads of the same prompt, in order — clean, edited, edited, clean. `repeatable` compares the two edited score arrays. `restored` checks exact equality of the two clean arrays. `js_bits` measures how much the next-token distribution moved. None of those fields tells you whether the answer is true.
- **`reconstruct`** estimates a target vector at each measured layer from the starting text and the transformation. **`match`** then compares those targets with candidates. You can inspect the ranking in `match.order` even when the result is ambiguous.
- **`sweep`** tests multiple strengths. Choose a layer and strength on calibration prompts, then check new prompts and unrelated skills before using the edit in your app.

[Direction math](src/origami/portable/direction.py) · [Session implementation](src/origami/portable/session.py) · [Guided calibration](docs/CALIBRATION.md) · [What a receiver can use](docs/SENSITIVITY.md)

</details>

## Run a relationship without an LLM

Try this with just `pip install origami-local`. The bundled **Compiler** profile tracks a small set of ownership changes. The people, objects and answer choices stay fixed. Only the event changes.

~~~python
from origami import Compiler

reader = Compiler.load()
for event in ["traded belongings", "stayed put", "glorpified belongings"]:
    text = (f"June has the key. Miles has the coin. Miles and June {event}. "
            "What does June hold now?")
    decision = reader.answer(text, ["key", "coin"])
    print(decision["route"], decision["answer"])
~~~

| Event | Result | Why |
|---|---|---|
| Traded belongings | `compiled coin` | June now holds Miles's coin. |
| Stayed put | `compiled key` | June kept the key. |
| Glorpified belongings | `abstain None` | The profile doesn't know what “glorpified” does. Fair enough. |

Use this when your problem fits a [supported transformation](docs/DEVELOPER_GUIDE.md#compile-a-relationship). The bundled profile has limited vocabulary and sentence patterns. It can't execute arbitrary instructions.

## Test a model change before shipping

Your assistant should change its answer when the **live** region changes. It should keep its answer when someone renames the ticket or swaps the order of the choices.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/switches-mobile.svg">
  <img src="docs/art/switches.svg" width="100%" alt="Paired test cases separate changes that should flip the answer from unrelated changes that should leave it alone.">
</picture>

Create a test file with the base install. Read the questions and expected answers in `switches.json` before running the live check. Replace `./my-model` with a supported local checkpoint and install its backend.

~~~sh
origami accept init switches.json
origami accept run ./my-model switches.json --out run.json --html run.html
origami accept check switches.json run.json --html rechecked.html
~~~

**A red result can mean the test worked.** On SmolLM2-135M, the first read got 4/8 presentations right and the final answer got 6/8. Two cases still changed with option order. Both required pairs failed. We would block that change.

Open `run.html` to inspect the errors. The last command rechecks saved predictions without loading weights. Use fresh output paths for each run.

For `accept run` and `accept check`, exit `0` means passed, `1` means the report is complete but requirements failed, and `2` means the check is invalid or incomplete. In CI, block on either nonzero result.

[Write an acceptance suite](docs/ACCEPTANCE.md) · [Audit an intervention](docs/AUDITING.md) · [Inspect a reconstructed answer](docs/READOUT.md)

## Real projects to borrow from

These are runnable examples with invented cases. [Get the example files](docs/START.md#scripts-and-notebooks) and [choose your PyTorch or MLX setup](docs/USE_CASES.md).

| Build this | Question worth testing |
|---|---|
| [Shelf Finder](examples/shelf_finder/README.md) | Can “I need both hands free while filming” find a **tripod** in a lending library without naming it? |
| [Support assistant](docs/USE_CASES.md#1-debug-a-support-bot) | Did the customer **request** a refund, or was it actually **sent**? Can you show the passage? |
| [Roleplaying journal](docs/USE_CASES.md#5-switch-the-narrator) | Can the narrator switch from “I” to “we” and keep the party at Cedar Keep? |
| [Coding assistant](docs/USE_CASES.md#6-propose-an-api-migration) | Can it change `client.fetch` to `client.retrieve` and keep the invoice arguments intact? |
| [Cross-model experiment](examples/field/interoperability.py) | Can a classifier built for one model use another model's internal vectors after alignment? |

## Developer toolbox

| I need to… | Open |
|---|---|
| Find supported models and backends | [Setup](docs/START.md) · [Checkpoints](docs/PORTABLE.md) · [Release status and limits](docs/ENGINES.md) |
| Build a training pipeline | [Developer guide](docs/DEVELOPER_GUIDE.md) · [Evolve](docs/EVOLVE.md) · [Datasets](docs/LESSONS.md) · [Selective review](docs/REVIEW.md) |
| Inspect hidden states and steer generation | [Field guide](docs/FIELD_GUIDE.md) · [Inside the model](docs/INSIDE.md) · [Calibration](docs/CALIBRATION.md) |
| Add memory, evidence and feedback | [Autonomous runtime](docs/AUTONOMOUS.md) · [Receiver control](docs/RECEIVER.md) · [Evidence integration](docs/INTEGRATION.md) |
| Compare methods and diagnose errors | [Workbench](docs/WORKBENCH.md) · [Benchmarks](docs/BENCHMARKS.md) · [Acceptance tests](docs/ACCEPTANCE.md) |
| Study training that **does update model weights** | [Adaptive training](docs/LEARNING.md) · [Generative fine-tuning](docs/GENERATION.md) · [Preservation experiments](docs/PRESERVATION.md) |
| Look up a method or default | [API reference](docs/API.md) · [Python signatures](docs/SYMBOLS.md) · [Guide for coding agents](llms.txt) |

### Quick fixes

- **`origami` command missing?** Activate the environment where you installed `origami-local`. Check `python -m pip show origami-local` and `origami --version`.
- **Workbench shows the same answer every time?** Recorded mode replays saved results. Choose **Live** to use your own weights. `origami ui --export demo.html` shares the bundled examples only.
- **No adapter to load?** Open the run's `index.html` and check the export decision. A completed training process can still fail its audit.
- **Running out of memory?** Start with the 135M example and one model path. A combined session holds two model instances. Weight-size limits exclude activation memory.

Keep prompts, model paths, predictions and private reports out of public issues. [Troubleshooting](docs/START.md#troubleshooting) · [Security](SECURITY.md)

[Back to the demo](#try-it-without-a-model) · [PyPI](https://pypi.org/project/origami-local/) · [Changelog](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [MIT license](LICENSE) · [Notices](NOTICE.md)
