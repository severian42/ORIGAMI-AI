# ORIGAMI · Relational intelligence for pretrained language models

**Evolve** · Teach a local decoder with verified attempts and paired lessons. Check what broke on separate prompts before exporting an adapter. Compare the routed model with the same adapter forced on in **Training → Evolve**. Install `origami-local[art]` to train. [Walkthrough and records](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/EVOLVE.md).

**Predictive preservation** · Try **Training → Before an update** offline. The optional PyTorch trainer can check proposed weight updates against watched answers and attempt a repair before applying them. Unseen answers can still change.

**Full generative training** · Install `origami-local[art]` and use `GenerativeTrainer` for full-weight fine-tuning, generated-answer checks and gated export. Try **Training → Free generation** offline. [Read the experiment](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/GENERATION.md).

**Adaptive Relational Training** · Open **Training** in the Workbench to replay four sequential lessons. Install `origami-local[art]` for local two-choice training and separate weight exports. [See the API, controls and limitations](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/LEARNING.md).

**Receiver lab** · Run `origami ui` for two recorded model probes. Bring a local decoder or install `origami-local[classifier]` and run `origami ui --classifier /path/to/folder`. [See the guide](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/SENSITIVITY.md).

**ORIGAMI is a lightweight relational intelligence framework for pretrained language models.** Measure, learn, reconstruct and manipulate relationships inside a model’s representations while its weights stay frozen.

[GitHub](https://github.com/severian42/ORIGAMI-AI) · [Installation guide](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/START.md) · [First notebook](https://github.com/severian42/ORIGAMI-AI/blob/main/examples/portable/First_steps.ipynb) · [Benchmarks](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/PANEL.md)

## Start without a model

Use a Python 3.11 or 3.12 virtual environment. Run these commands from any folder.

~~~sh
python -m pip install --upgrade origami-local
origami ui
~~~

In the browser, choose **Direction lab → Recorded → SmolLM3 → Color shift**. Set strength to **0.5**. At layer 27 the top word changes from *red* to *blue*. Switch to layer 9 and it stays *red*. You can replay this experiment without a GPU, checkpoint download or API key. Press **Ctrl+C** to stop the server.

Prefer the terminal? Run `origami intrinsic demo` to check the installation with a synthetic reconstruction task. Look for 48 correct decisions out of 48.

## Use a live model

Choose one backend. Each command installs the base package too.

| Backend | Install |
|---|---|
| PyTorch and Hugging Face | `python -m pip install --upgrade "origami-local[hf]"` |
| MLX on Apple Silicon | `python -m pip install --upgrade "origami-local[apple]"` |

For a first measurement, the command below downloads SmolLM2-360M and compares two prompts across three layers. Use `--backend mlx` for the Apple extra.

~~~sh
origami model measure smollm2 "The server is online." "The server is offline." --backend hf --download
~~~

For an existing checkpoint, replace `smollm2` with its local directory and omit `--download`. [Supported checkpoints and formats](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/PORTABLE.md)

## New in 1.2 · Calibrate a reversible change

In **Calibrate**, compare the recorded **Edit** and **Preserve** runs, or pick **Live · My model → Find local models**. Supply examples, independent checks and prompts to protect. Set review limits before searching. Expand **Evaluate a batch** to compare up to 64 fresh labeled cases with the original and a simple cutoff. Check which correct answers are lost or sent to review. A failed check keeps the original behavior. A successful check only covers your examples.

Use `origami model discover` to find local candidates, `model.score_choices()` for two single-token completions, `model.calibrate()` for a guided search and `guide.evaluate()` for held-out decisions. [Python and Workbench walkthrough](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/CALIBRATION.md)

## Audit a model decision

Run this after caching the model above. The installation name is `origami-local` and the Python import is `origami`. This example saves the audit in the current directory.

~~~python
import origami

backend = "hf"  # Change to "mlx" for the Apple Silicon install.
with origami.autonomous("smollm2", backend=backend) as model:
    result = model.audit(
        "Ticket 42. The refund was sent on Monday. Ticket 87 is still pending. "
        "Has the money for ticket 42 been sent yet?",
        ["Sent", "Pending"],
    )
    stages = result.inspect()
    print(stages["order_winners"], stages["edited_native"], result.answer)
    result.visualize("audit.html")
    result.export_evidence("evidence")
~~~

~~~sh
origami evidence verify evidence
origami evidence view evidence --html replay.html
~~~

Use fresh output paths. Full capture requires extra forward passes and parameter hashing. The HTML and raw evidence are sensitive. Ordinary `model.reflect` calls retain only a lightweight decision trace. The optional control experiment tests a specified target against competing labels and protected prompts. A passing mechanical check does not guarantee that the answer is correct.

The framework also includes portable inference, a separate relational compiler and optional training tools. See the [example scripts](https://github.com/severian42/ORIGAMI-AI/tree/main/examples/field) and [seven-task training notebook](https://github.com/severian42/ORIGAMI-AI/blob/main/examples/benchmark/Multitask.ipynb) in the repository. Training extras may require a separate dependency environment.
