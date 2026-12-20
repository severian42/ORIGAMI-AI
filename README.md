<h1 align="center">
<picture>
  <source media="(max-width: 620px)" srcset="docs/art/origami-mobile.svg">
  <img src="docs/art/origami.svg" width="100%" alt="ORIGAMI · Operational Relational Intelligence. A folded crane flies over a sea of signals.">
</picture>
</h1>

<p align="center">
  <strong>Change one hidden state. Watch the answer move. Put it back.</strong><br>
  PyTorch · Transformers · MLX · MIT · v1.0.1
</p>

<p align="center">
  <a href="#try-it-without-a-model">Quickstart</a> ·
  <a href="#bring-your-own-checkpoint">Models</a> ·
  <a href="#your-first-real-audit">Audit</a> ·
  <a href="#would-you-ship-this-decision">Task tests</a> ·
  <a href="docs/ACTIVATION_AUDIT.md">Math</a>
</p>

**ORIGAMI** is a local Python toolkit for testing which relationships a language model can use. Measure a pattern inside a frozen model, apply a temporary change during inference, then check what happened to the answer. The weights stay untouched.

The aliens called it *inverse relational information geometry*. We asked them for a demo.

## They sent us a boat

We ran one prompt through SmolLM3 nine times, turning up the strength of a hidden-state edit. At strength 0.2, **red** was still the most likely next token. At 0.3, **blue** took the lead.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/boat-mobile.svg">
  <img src="docs/art/boat.svg" width="100%" alt="Recorded SmolLM3 layer 27 sweep. At strength 0.5, blue rises from 0.36% to 55.43% and red falls from 69.44% to 0.29%.">
</picture>

**The boat is still red.** We made the model get an easy question wrong on purpose. That lets us test three things independently. Can we move the answer? Does it matter where we intervene? Can we put everything back?

At strength 0.5, the probability of the next token being “blue” rose from **0.36% to 55.43%**. Removing the edit restored every original score. Each marker is a [recorded sample](src/origami/workbench/examples.json). Only two tokens are plotted. [See the numbers](docs/EVIDENCE.md)

## Try it without a model

Use Python 3.11 or 3.12 from the repository root. The distribution is **origami-local**. Import it as **origami**.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
origami ui
~~~

1. In **Direction lab**, select **Recorded → SmolLM3 → Color shift**. Set layer 27 to strength 0.5. Then try layer 9. Same prompt. Different winner.
2. Click **Check the source**. A separate, unedited reader sees a red boat and a blue kayak. Check which object the quote describes.
3. Try **Missing evidence**. What should the reader do when the answer is absent?

Recorded mode includes 30 runs from five checkpoints. Export a standalone replay with `origami ui --export demo.html`. [Windows and offline setup](docs/START.md) · [Workbench tour](docs/WORKBENCH.md) · [Notebook](examples/portable/First_steps.ipynb)

## What actually moved?

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/geometry-mobile.svg">
  <img src="docs/art/geometry.svg" width="100%" alt="Direction lab schematic. Three red-to-blue pairs yield a direction per layer. Add it to the last prompt state and restore its length. At strength 0.5, layers 9 and 18 keep red on top. Layer 27 picks blue.">
</picture>

A **hidden state** is a list of numbers a model passes from one layer to the next. The layers that still have to use those numbers are the **receiver**.

Direction lab measures the difference between “red door” and “blue door,” then does the same for a car and a cup. Averaging the normalized differences gives a direction at each sampled layer. The boat never appeared in those examples.

At **one layer per run**, we add a scaled direction to the boat prompt’s last token, restore the vector’s length and let the receiver finish. The arrows are schematic. The [calculation](docs/WORKBENCH.md#under-the-hood) runs in the model’s own dimensions.

## Why another framework?

If a prompt solves it, ship the prompt. Reach for ORIGAMI when you need to explain a change, reproduce it and find out what else it broke.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/methods-mobile.svg">
  <img src="docs/art/methods.svg" width="100%" alt="Retrieval adds context to the prompt. LoRA learns a low-rank update. ORIGAMI can temporarily change an activation between frozen layers.">
</picture>

**Need a missing document?** Retrieve it. **Need a lasting behavior?** Consider LoRA. **Already using either?** Test whether the model uses the right fact, which layer responds and whether the change damages another answer.

You can build these experiments with low-level hooks. ORIGAMI packages the probes, controls, rollback checks and [task tests](docs/ACCEPTANCE.md) together. [Prior work and limits](docs/ACTIVATION_AUDIT.md#prior-work-and-scope)

## Bring your own checkpoint

Stop the demo with Ctrl+C. In the same environment, point ORIGAMI at a local, supported Transformers safetensors folder with its tokenizer. For supported MLX checkpoints on Apple Silicon use `python -m pip install '.[apple]'`.

~~~sh
python -m pip install '.[hf]'
export MODEL="/path/to/checkpoint"
origami model info "$MODEL"
~~~

~~~python
import os
import origami

with origami.autonomous(os.environ["MODEL"]) as bot:
    model = bot.session
    pairs = [(f"The {x} is red. Color:", f"The {x} is blue. Color:")
             for x in ("door", "car", "cup")]
    change = model.learn(pairs)
    for layer in model.layers:
        run = model.sweep("The boat is red. Color:", change, layer=layer)
        i = run["strengths"].index(0.5)
        print(layer, run["winners"][0], run["winners"][i], run["restored"])
~~~

Prefer a UI? Run `origami ui --model "$MODEL"` and press **Run locally**. Your checkpoint supplies the layer numbers. It may react differently or barely move. Check the token probabilities even when the winner stays the same.

[Supported formats](docs/PORTABLE.md) · [Already loaded a PyTorch model?](docs/AUTONOMOUS.md) · [Runnable example](examples/portable/first_run.py) · [Optional first download](docs/WORKBENCH.md)

## Your first real audit

**Did the edit change the winner, or did the model just like option A?**

Unlike the color demo, this audit needs no example pairs. It rotates the options with and without the question to estimate how much of the signal comes from their order. It then tests a small change at one of three measured layers.

~~~python
import os
import origami

with origami.autonomous(os.environ["MODEL"]) as bot:
    result = bot.audit(
        "Iris arrived after Chen. Noor arrived after Iris. Who came last?",
        ["Iris", "Chen", "Noor"],
    )
    stages = result.inspect()
    print(stages["order_winners"], stages["order_disagreements"])
    print(stages["draft"], stages["calibrated"], stages["edited_native"])
    print(stages["proposal"], result.answer, result.action)
    print(result.verify(origami.Receiver("Noor")))

    result.visualize("audit.html")
    result.export_evidence("arrival.evidence")
~~~

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/handoff-mobile.svg">
  <img src="docs/art/handoff.svg" width="100%" alt="Expected full-audit checks. Transplant the edited state into a clean run to reproduce edited logits. Cancel the edit at the next block to recover the original logits.">
</picture>

**Transplant** asks whether the saved vector is enough to reproduce the effect. **Cancellation** asks whether the effect vanishes when the original vector goes back in. A full audit compares every next-token score, repeats the controls in the opposite direction and checks the loaded parameters.

Open `audit.html` to choose a target and see its lead or deficit against the strongest rival. The target enters **after** the decision. Look for a causal result before claiming an intervention. A skipped probe or a lightweight trace provides less evidence.

<details>
<summary><strong>Read the decision one stage at a time</strong></summary>

| Field in <code>result.inspect()</code> | Question it answers |
|---|---|
| <code>draft</code> and <code>first_read</code> | What did it say first? With supplied choices these agree. With generated drafts they can differ. |
| <code>order_winners</code> and <code>balanced</code> | Do the raw picks change when the options rotate? Which choice wins on mean score? |
| <code>calibrated</code> | Who wins after discounting the blank-question scores? |
| <code>edited_native</code> | What did the edited first prompt alone pick? The older <code>native</code> key names that pick when edited. |
| <code>proposal</code> | Did the bounded edit vote change the calibrated winner? |
| <code>answer</code> | Did the optional reviewer accept or veto a revision? |

If the mean already picked Noor, averaging alone could have produced that answer. Compare calibration with the proposal to isolate the edit vote.

</details>

Verify a saved bundle offline with `origami evidence verify arrival.evidence --target Noor`. Use fresh output paths. **Keep reports private.** They can contain prompts, model outputs and activation data. [Verification limits](docs/AUDITING.md) · [Independent SVD calculation](src/origami/auditing/verify.py)

## Would you ship this decision?

An operations bot has to name the live region. The last **completed** switch wins. A planned switch does nothing. Renaming the ticket had better do even less.

<picture>
  <source media="(max-width: 620px)" srcset="docs/art/switches-mobile.svg">
  <img src="docs/art/switches.svg" width="100%" alt="Expected answers in the starter contract. East is live while West is planned. Completing the switch changes the answer to West. Renaming the original ticket keeps East.">
</picture>

~~~sh
origami accept init switches.json
origami accept run "$MODEL" switches.json --out run.json --html decisions.html
origami accept check switches.json run.json
~~~

Set your expectations **before** scoring. Each case runs from every cyclic starting order. Both sides of a pair must be right every time. Two identical wrong answers still fail. The starter also protects a separate West-only case. For this exact grammar a [tiny rule](examples/portable/switch_rule.py) gets all four right.

**Exit 0** passes. **Exit 1** means the task failed and you still get a report. **Exit 2** means the check could not finish. [Write a contract with your own cases and required abstentions](docs/ACCEPTANCE.md)

## Which test do you need?

| Call | Result | Prompt reads with k supplied choices |
|---|---|---|
| `bot.reflect(question, choices)` | Lightweight score trace | 2k + 2 with an edit, plus 2 for a disputed revision |
| `bot.audit(question, choices)` | Decision and full causal evidence when an edit runs | Reflection plus 11 on PyTorch or 12 on MLX |
| `bot.session.audit(prompt, relation)` | Next-token comparison using your own direction | 4, clean → edit → edit → clean |
| `suite.run(bot)` | Labeled acceptance report | k full reflections per case |

Here `bot` comes from `origami.autonomous`. Explore [receiver controls](docs/AUDITING.md), [source and subject checks](docs/READOUT.md#right-quote-wrong-subject) or [automatic drafts](docs/SELF_AUDIT.md). For unattended jobs, [isolate requests](docs/PREVIEW.md#independent-requests). Portable generation is greedy and capped at 256 new tokens.

## Show me the receipts

- **Control** · All 45 recorded sweeps recovered the original logits after the edit was removed. The three-pair diagnostic uses 36 prompt reads. The four readers share one additional generation.
- **Usefulness** · On 350 multiword question/model pairs, the relational reader fixed 19 exact answers and broke 17 relative to the native draft. A simpler cosine reader got more right overall. [Evidence and replication](docs/EVIDENCE.md)

**Final transmission from Earth** · The boat is red. The aliens have requested a second opinion.

[Engine status](docs/ENGINES.md) · [Train and Compiler](docs/RELEASE.md) · [Preview scope and feedback](docs/PREVIEW.md) · [Contributing](CONTRIBUTING.md) · [Safety](SECURITY.md) · [Notices](NOTICE.md) · [Changes](CHANGELOG.md) · [Crane mark](docs/art/crane.svg)
