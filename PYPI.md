![ORIGAMI • Recursive Self Improvement for LLMs and machine learning • PyTorch and MLX](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/origami.svg)

# ORIGAMI

## Recursive self-improvement for local LLMs

**Evolve lets a model practice a skill, learn from checked answers and try again.** You supply examples, a way to check the answers and skills to protect. Evolve trains a removable LoRA adapter on PyTorch or Apple MLX. The original weights stay frozen. A failed final audit blocks export.

**New in 5.0** · Try a resumable job, check for regressions, and export only the skills that pass. Existing RSI and Evolve workflows are still available. [Guide](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/UNIFIED50.md) · [Evidence and limitations](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/UNIFIED50_RESULTS.md).

~~~sh
python -m pip install -U origami-local
origami evolve demo
~~~

This replays saved experiments without downloading a model. For training, install `origami-local[apple]` for MLX or `origami-local[evolve]` for PyTorch.

## Run a live job

~~~sh
python -m pip install -U "origami-local[hf]==5.0.0"
origami job init lesson.json
origami job inspect lesson.json
origami job ui lesson.json --model /path/to/local/checkpoint --out private-run
~~~

For native Apple MLX, install `origami-local[apple]==5.0.0` instead. Supply a supported local model directory. Open the printed address, check the inputs and run through the audit. The original weights stay frozen. A prompt may win without any training, or every update can be refused.

[Map your dataset](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/UNIFIED50.md#try-your-own-data-without-a-model) · [Python API](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/API.md) · [Coding agent guide](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/llms.txt)

[Try the demo](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#try-it-without-a-model) · [Train a skill](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#train-your-first-adapter) · [Look inside a model](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#look-inside-a-frozen-model) · [Build an app](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#add-a-review-queue) · [Examples](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#real-projects-to-borrow-from) · [Toolbox](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#developer-toolbox) · [API](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/API.md)


[Autonomous Observation Discovery](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/OBSERVATION41.md) finds combinations of binary readings that reveal hidden state. Learn a finite program, check it against an optional task and run a targeted experiment from an unknown start. Experimental, NumPy only.

[Experimental system identification](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/IDENTIFICATION40.md) learns a small executable model from a resettable simulator and a query budget. Inspect inferred operations, check longer sequences and extend the model with new commands. NumPy only.

[Compositional Relational Dynamics](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DYNAMICS39.md) learns tiny reversible programs from short endpoint checks. Includes uncertainty-driven questions, explicit verification and a local example requiring only NumPy. Experimental.

[Contextual Relational Synthesis](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/CONTEXT38.md) tests how order changes the answer using frozen representations. Fit an individual reader or resolve one exclusive assignment from four prompts. Experimental and session-only.

[Receiver Synthesis](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SYNTHESIS37.md) tests a small reader on frozen representations. Compare paired examples, check transfer and reject changes that lose protected answers. Experimental and session-only.

[Adaptive Receiver Engineering](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RECEIVER36.md) checks whether a local classifier can keep its original behavior, use a calibrated readout, or benefit from training. Try a reversible comparison on MLX or PyTorch. [Evidence and costs](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RECEIVER36_RESULTS.md).

[Adaptive Learning Strategy Discovery](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DISCOVERY.md) compares paired training recipes on PyTorch or MLX. Trials share one work budget. Inspect a held-out result, then return to the original model. [Measured costs and limits](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DISCOVERY_RESULTS.md).

[Receiver-Guided Relational Mastery](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/MASTERY.md) adds an experimental paired training objective and a bounded planner for reversible grids. [Compare model answers and tool-assisted results](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/MASTERY_RESULTS.md).

## What does Evolve actually do?

Imagine asking a coding assistant to ignore every `build` directory. It suggests `/build/`. That works at the repository root and misses `src/build/output`. A checker can catch the mistake before it becomes a training example.

| You supply | Evolve does |
|---|---|
| Example requests and correct answers | Trains a small adapter and keeps the original model available. |
| Practice requests and a trusted checker | Tries answers, screens verified attempts and mixes eligible ones into later training batches. |
| Validation examples and existing skills to protect | Keeps or reverses each update, then practices again with the retained model. |
| A separate final test | Compares against the original and exports a skill only if every required check passes. |

### Can the model learn how to practice?

**[Evolve 3.3 · Teach the relationship inside the model](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/CURRICULUM.md)** One step east and two steps east both mean “east.” If the next move is west, that lost distance matters. Give `RSI.curriculum` verified paths, train small adapters and check whether the model uses that distinction on a new route. **Experimental.** Neither model beat its control on unseen pairs. [Experiment and limits](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/CURRICULUM_RESULTS.md).

**[Evolve 3.2 · Choose a teaching strategy](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ADAPTIVE32.md)** Give your local model the same verified lesson in several ways. `task.adapt(...)` compares the results on separate practice exams. It can keep the original model. Only the selected recipe reaches the final audit. [What changed inside two models?](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ADAPTIVE32_RESULTS.md)

**[Evolve 3.1 · Will it survive a change of format?](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INVARIANT.md)** Try moving a question below its choices or swapping A and B. Give Evolve the correct meaning once. It builds paired examples, trains a small adapter and checks whether the answer survives every required layout. [See the two-model comparison with ordinary augmentation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INVARIANT_RESULTS.md). The extra loss remains experimental.

**[Evolve 3.0 · Three learning loops](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RECURSIVE.md)** lets you try it locally. The first loop trains a skill. The second picks a question that can separate competing explanations for a mistake. The third compares ways of learning across earlier tasks and saves a recipe for a fresh model. You still control the answer key and release gates.

For example, give `GitVerifier.suggest_probe` two ignore rules that pass your tests. It can invent a file path where they disagree. With a family of labelled tasks, `RecursiveLearner.fit` can learn how much to favor such questions during training. In our six-task SmolLM2 study the controller identified the right rule in 12 of 12 runs. Zero of those 12 adapters passed on a new question format. Treat this as experimental. [See what transferred and what failed](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RECURSIVE_RESULTS.md).

**Earlier in 2.6** · [Check old skills before training](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RSI.md#is-the-model-ready) · [Inspect practice and generation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RSI.md#what-actually-happened) · [Verify a saved decision](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RSI.md#reproduce-a-decision)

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

Pass a checker like this to `task.run(..., verify=check)` with contracts for the teaching and practice prompts. [Run the full .gitignore experiment](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/git_rules/README.md) or start with an editable sample.

~~~sh
origami rsi init task.json
origami rsi inspect task.json
~~~

This creates and validates an editable example without a model. [Train it on PyTorch or MLX](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RSI.md#first-run) · [Compare review strategies](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RSI.md#choose-how-corrections-are-found)

## The 3 a.m. test

You're building an on-call bot. Two alerts arrive for the same server. Only one word changes.

| What the bot reads | What it should do |
|---|---|
| Mail server · severity **HIGH** | `page now` |
| Mail server · severity **LOW** | `log only` |

A bot that always pages you gets **50% accuracy** and **zero complete pairs**. You still wake up every night.

That's the idea behind ORIGAMI. Write down **what should change** (the action when severity changes) and **what should stay the same** (the action when someone renames the server). Then test both. If severity is missing, you can also teach your app to ask a human.

For a reliable severity field, ship the `if` statement. We use this tiny problem because you can check the answers by eye. The [support requests](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#what-changed-on-real-support-requests) further down arrive as free text.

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

[See what Git missed, how we corrected it and how to reproduce the comparison](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/git_rules/README.md#how-to-read-the-results).

## Try it without a model

In a [fresh Python 3.11 or 3.12 environment](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/START.md#install-and-open-the-workbench), run these two commands.

~~~sh
python -m pip install -U origami-local
origami evolve demo
~~~

This replays two recorded runs. No model download, GPU or API key required. Look for the alert result.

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

![Across three rounds, correct prompts climb from 12 to 22 to 24 out of 24. Fully correct pairs climb from zero to 10 to 12 out of 12.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/pair-progress.svg)

Each linked pair represents two versions of one alert, grouped here by score. In round one, **every pair had exactly one right answer**. By round three, the candidate handled both versions of all 12 alerts.

- Switch to **Final audit** for the 64 new pairs from the terminal. These are separate from the 12 pairs used to judge training rounds.
- Select **Force adapter on** to isolate the effect of routing. The switch explains some of the preservation.
- Try **Inventory orders** to see a blocked export. A failed run still produces a useful report.

[Workbench tour](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/WORKBENCH.md) · [Recorded alert data](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/src/origami/workbench/alerts.json) · [How Evolve makes each decision](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/EVOLVE.md)

## Earlier additions in 2.4

A customer writes “I was billed twice.” Your bot picks **A. Billing** over **B. Delivery**. You swap the labels. It still picks **A**. Oops.

Evolve can now help at each step of a two-choice task. Each tool is optional.

| Your question | What to try |
|---|---|
| Which mistakes deserve a human review? | [Decision guide](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DECISION_GUIDE.md) ranks examples using uncertainty, inconsistent answers or disagreement with a local D1 model. You set the review budget and verify the correction. |
| I have 20 verified corrections and time for four. Which four? | [Correction planner](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/PREDICTIVE_LEARNING.md) estimates how a lesson might affect separate reference examples before updating any weights. |
| Will it still pick Billing when Billing is B? | [Signal preservation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SIGNAL_PRESERVATION.md) trains on both orders and can penalize a preference for one label. Test a fresh layout before keeping the adapter. |
| Did the model actually return the letter my app expects? | The [transfer report](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SIGNAL_PRESERVATION.md#why-did-the-model-miss-a-correct-answer) counts cases where the right letter beat the other letter but a different token won overall. |

**Start with the audit.** The forecast and training penalty are experimental. In our [two-model test](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ENGINES.md), neither proposed adapter passed all the checks. The penalty is off by default.

From a [matching source checkout](https://github.com/severian42/ORIGAMI-AI/tree/v5.0.0), try the sample reviews with the base install. No model download or training required.

~~~sh
python examples/v22/guided.py
~~~

To run it on your own checkpoint, follow the [PyTorch and Apple MLX examples](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SIGNAL_PRESERVATION.md#try-it-locally).

## Pick your starting point

Start with the job you have. Frozen inference and the Compiler work without an Evolve run.

| Your problem | Start here | What you get |
|---|---|---|
| My bot keeps making the same mistake. | [Evolve](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#train-your-first-adapter) | A removable skill and a report of gains and losses |
| The right answer depends on who did what. | [Compiler](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#run-a-relationship-without-an-llm) | A small standalone decision or an abstention |
| I want to see why a model responds differently. | [Frozen inference](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#look-inside-a-frozen-model) | Layer measurements and a reversible experiment |
| My app needs to know when to defer. | [EvidenceSession](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#add-a-review-queue) | A label or a review decision with a trace |
| I'm shipping a model change. | [Acceptance tests](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#test-a-model-change-before-shipping) | A repeatable check for regressions |

**Already using LoRA?** Keep your normal comparison against the base model. Add paired tests, count old answers lost and try forcing the skill on. Those checks tell you whether the update worked, whether routing protected you and which cases still need attention. Evolve's verified loader expects its own adapter and report. You can run the inference tools separately on compatible checkpoints.

## Train your first adapter

Evolve trains a small set of extra weights called a **LoRA adapter**. The base weights stay frozen. The example downloads SmolLM2-135M and teaches the included synthetic alert lesson locally. No repository clone required. [Already have your own data?](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#bring-your-own-data)

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --rehearsal adaptive --step-projection --out origami-runs/alerts
~~~

Open **`origami-runs/alerts/index.html`**. Use a new output directory for every run.

| If the report says… | What to do |
|---|---|
| **Export passed** | Keep `skill.safetensors` and `report.json` together. [Load them in Python](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#use-it-in-python) with the same base model. |
| **Export blocked** | Check the failed requirement and old answers lost. Keep the original model in service. Get fresh test examples before evaluating a revised approach. |

### What happens during a round? Where does the self-improvement come from?

1. **Practice.** The model attempts new prompts. You supply a trusted way to check its answers. For this lesson, the checker knows the exact expected response.
2. **Screen.** Evolve compares successful attempts with separate reference examples, including their internal representations. A familiar-looking answer still has to pass the checker.
3. **Rehearse.** The optimizer mixes teaching examples, verified practice and reminders of older skills. `--rehearsal adaptive` keeps verified pairs together and adjusts exposure. `--step-projection` limits the size of the update after each step.
4. **Keep or reverse.** Validation measures the new skill and protected behaviors. A proposed round can be rolled back. Useful practice examples can survive a rejected round.
5. **Audit once.** Separate prompts decide whether the adapter can be exported. Compare the original, routed and always-on results.

The loop can improve on its own attempts **within the task you define**. It needs a verifier, examples and a stopping budget. It cannot check a capability you never tested.

[Adaptive rehearsal](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/REHEARSAL.md) · [Write a verifier](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/generative/custom_evolve.py) · [Protect your own skills](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DEVELOPER_GUIDE.md)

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

Omni gets a chat-formatted inventory exercise by default. Open `stock-run/index.html` and check what the model learned and what it forgot. Try `origami evolve init --omni stock.json` to inspect and edit the full lesson. For Hugging Face Datasets install `origami-local[apple,data]`. [Apple setup, batch agent and model limits](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/APPLE.md).

**Would that extra reviewer actually help?** Check the simplest two-prompt agreement first. [ConsensusGate](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INTEGRATION.md#does-a-verifier-help) can skip a verifier that creates extra reviews. Use `--family` during lesson preparation to hold out entire situations instead of mixing their paraphrases across splits.

[Model setup and memory](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DEVELOPER_GUIDE.md#set-up) · [Offline installation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/START.md#installing-offline) · [Run the notebook](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/generative/Evolve.ipynb)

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

[Build-bot walkthrough](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/BUILDS.md) · [Hugging Face datasets](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/LESSONS.md#hugging-face-and-python) · [Custom training in Python](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DEVELOPER_GUIDE.md#train-from-python)

### Use your own CSV or JSONL file

Map your columns to the prompt, answer and optional pair ID. Here's the command for a local JSONL file with `question`, `response` and `case_id` fields.

~~~sh
origami evolve prepare my.jsonl --prompt question --answer response --pair case_id --out support.json
~~~

Start with at least 48 distinct records. The default import reads the first 128. Keep both halves of each pair inside the limit. Omit `--pair` if you have individual examples. Check that related customers, documents and paraphrases stay on the same side of your train/test boundary. Keep official test data out of the importer.

Before training, edit the old-skill examples to represent what your users rely on. A support bot might need to keep copying ticket IDs exactly, even while learning new routing labels.

## Add a review queue

The alert adapter trained on two answers. What happens when the severity is **unknown**?

ORIGAMI 2.0 can compare two signals from the same base checkpoint. **Evolve** generates an answer using the skill. A **frozen classifier** predicts a label from the numbers inside the unchanged model. You fit that classifier on separate labeled examples, including requests where the right action is review.

![On one storage alert the adapter suggested page now. The frozen classifier at layer 15 chose review. The selected frozen policy returned no answer.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/evidence-trace.svg)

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

If a verified adapter cannot load, use `on_error="review"` to send requests to review. See the [failure handling guide](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INTEGRATION.md).

**Budget for two model instances.** The session runs both paths even when one wins calibration. It handles 2–64 answer labels plus review. For a lower-cost alternative, try [single-adapter review](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/REVIEW.md). If you already store predictions and vectors, [fit the controller directly with NumPy](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INTEGRATION.md).

## What changed on real support requests?

We tested three routing tasks on **713 held-out BANKING77 requests** using SmolLM2-135M. A correct decision could be a supported intent or a correct referral to review. Below, each small bar counts one request that went from wrong to right or vice versa.

![Compared with the frozen classifier, the adaptive policy fixed 24 errors, introduced 15 and improved from 618 to 627 correct decisions out of 713.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/paired-outcomes.svg)

| Approach | Correct / 713 | Wrongly assigned instead of reviewed / 237 |
|---|---:|---:|
| Frozen classifier, 240 calibration examples per task | 618 | 19 |
| Tuned fixed blend | 627 | 25 |
| ORIGAMI adaptive policy | 627 | 22 |
| Frozen classifier with 272 extra labeled examples per task | 643 | 13 |

**Which would you ship?** The adaptive policy tied the fixed blend and made three fewer unwanted assignments. A frozen classifier with more labels beat both. The nine-decision gain over the first row was uncertain. Reading both paths on CPU took about 58 seconds across the test set, versus 32 seconds for frozen features alone, before training and calibration costs. If a wrong assignment costs more than a review, measure that cost directly.

[Data, timing, uncertainty and reproduction steps](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INTEGRATION.md#local-evaluation-on-support-requests) · [Benchmark code](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/benchmarks/evidence_integration.py)

## Look inside a frozen model

**Can you make a model get an easy question wrong on purpose?** Try this in the recorded Workbench. No adapter or training required.

Open `origami ui` → **Direction lab → Recorded → SmolLM3 → Color shift**. The model reads `The boat is red. Color:`. We're going to try to make it say *blue* without changing the prompt or its weights.

![Measure red to blue changes on a door, car and cup. Turn the last prompt state toward that direction. At strength 0.5, only the edit at layer 27 makes blue win.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/geometry.svg)

1. **Measure.** Give ORIGAMI three before-and-after examples. In each pair, keep the object and change the color. The boat never appears in those examples.
2. **Intervene.** At one layer, nudge the internal vector at the last prompt token toward the measured change. Restore its original length.
3. **Read.** Let the rest of the model finish. We call those remaining layers and the output head the **receiver**. Can they use the change?

![Recorded SmolLM3 layer 27 sweep. Blue overtakes red between strengths 0.2 and 0.3. At 0.5, blue has 55.43 percent probability and red has 0.29 percent.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/boat.svg)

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

### What do learn, audit and reconstruct actually compute?

- **`learn`** measures the last prompt token at three depths. At each depth it normalizes the before and after vectors, takes their difference, normalizes each difference, then averages the directions. Optional `protect=` pairs remove directions associated with changes you want to ignore. The result is normalized again. No optimizer runs.
- **`audit`** runs four reads of the same prompt, in order — clean, edited, edited, clean. `repeatable` compares the two edited score arrays. `restored` checks exact equality of the two clean arrays. `js_bits` measures how much the next-token distribution moved. None of those fields tells you whether the answer is true.
- **`reconstruct`** estimates a target vector at each measured layer from the starting text and the transformation. **`match`** then compares those targets with candidates. You can inspect the ranking in `match.order` even when the result is ambiguous.
- **`sweep`** tests multiple strengths. Choose a layer and strength on calibration prompts, then check new prompts and unrelated skills before using the edit in your app.

[Direction math](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/src/origami/portable/direction.py) · [Session implementation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/src/origami/portable/session.py) · [Guided calibration](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/CALIBRATION.md) · [What a receiver can use](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SENSITIVITY.md)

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

Use this when your problem fits a [supported transformation](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DEVELOPER_GUIDE.md#compile-a-relationship). The bundled profile has limited vocabulary and sentence patterns. It can't execute arbitrary instructions.

## Test a model change before shipping

Your assistant should change its answer when the **live** region changes. It should keep its answer when someone renames the ticket or swaps the order of the choices.

![Paired test cases separate changes that should flip the answer from unrelated changes that should leave it alone.](https://raw.githubusercontent.com/severian42/ORIGAMI-AI/v5.0.0/docs/art/switches.svg)

Create a test file with the base install. Read the questions and expected answers in `switches.json` before running the live check. Replace `./my-model` with a supported local checkpoint and install its backend.

~~~sh
origami accept init switches.json
origami accept run ./my-model switches.json --out run.json --html run.html
origami accept check switches.json run.json --html rechecked.html
~~~

**A red result can mean the test worked.** On SmolLM2-135M, the first read got 4/8 presentations right and the final answer got 6/8. Two cases still changed with option order. Both required pairs failed. We would block that change.

Open `run.html` to inspect the errors. The last command rechecks saved predictions without loading weights. Use fresh output paths for each run.

For `accept run` and `accept check`, exit `0` means passed, `1` means the report is complete but requirements failed, and `2` means the check is invalid or incomplete. In CI, block on either nonzero result.

[Write an acceptance suite](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ACCEPTANCE.md) · [Audit an intervention](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/AUDITING.md) · [Inspect a reconstructed answer](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/READOUT.md)

## Real projects to borrow from

These are runnable examples with invented cases. [Get the example files](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/START.md#scripts-and-notebooks) and [choose your PyTorch or MLX setup](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/USE_CASES.md).

| Build this | Question worth testing |
|---|---|
| [Shelf Finder](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/shelf_finder/README.md) | Can “I need both hands free while filming” find a **tripod** in a lending library without naming it? |
| [Support assistant](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/USE_CASES.md#1-debug-a-support-bot) | Did the customer **request** a refund, or was it actually **sent**? Can you show the passage? |
| [Roleplaying journal](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/USE_CASES.md#5-switch-the-narrator) | Can the narrator switch from “I” to “we” and keep the party at Cedar Keep? |
| [Coding assistant](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/USE_CASES.md#6-propose-an-api-migration) | Can it change `client.fetch` to `client.retrieve` and keep the invoice arguments intact? |
| [Cross-model experiment](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/examples/field/interoperability.py) | Can a classifier built for one model use another model's internal vectors after alignment? |

## Developer toolbox

| I need to… | Open |
|---|---|
| Find supported models and backends | [Setup](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/START.md) · [Checkpoints](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/PORTABLE.md) · [Release status and limits](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ENGINES.md) |
| Build a training pipeline | [Developer guide](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/DEVELOPER_GUIDE.md) · [Evolve](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/EVOLVE.md) · [Datasets](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/LESSONS.md) · [Selective review](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/REVIEW.md) |
| Inspect hidden states and steer generation | [Field guide](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/FIELD_GUIDE.md) · [Inside the model](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INSIDE.md) · [Calibration](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/CALIBRATION.md) |
| Add memory, evidence and feedback | [Autonomous runtime](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/AUTONOMOUS.md) · [Receiver control](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/RECEIVER.md) · [Evidence integration](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/INTEGRATION.md) |
| Compare methods and diagnose errors | [Workbench](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/WORKBENCH.md) · [Benchmarks](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/BENCHMARKS.md) · [Acceptance tests](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/ACCEPTANCE.md) |
| Study training that **does update model weights** | [Adaptive training](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/LEARNING.md) · [Generative fine-tuning](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/GENERATION.md) · [Preservation experiments](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/PRESERVATION.md) |
| Look up a method or default | [API reference](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/API.md) · [Python signatures](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/SYMBOLS.md) · [Guide for coding agents](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/llms.txt) |

### Quick fixes

- **`origami` command missing?** Activate the environment where you installed `origami-local`. Check `python -m pip show origami-local` and `origami --version`.
- **Workbench shows the same answer every time?** Recorded mode replays saved results. Choose **Live** to use your own weights. `origami ui --export demo.html` shares the bundled examples only.
- **No adapter to load?** Open the run's `index.html` and check the export decision. A completed training process can still fail its audit.
- **Running out of memory?** Start with the 135M example and one model path. A combined session holds two model instances. Weight-size limits exclude activation memory.

Keep prompts, model paths, predictions and private reports out of public issues. [Troubleshooting](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/docs/START.md#troubleshooting) · [Security](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/SECURITY.md)

[Back to the demo](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/README.md#try-it-without-a-model) · [PyPI](https://pypi.org/project/origami-local/) · [Changelog](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/CHANGELOG.md) · [Contribute](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/CONTRIBUTING.md) · [MIT license](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/LICENSE) · [Notices](https://github.com/severian42/ORIGAMI-AI/blob/v5.0.0/NOTICE.md)
