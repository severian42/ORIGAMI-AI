<p align="center">
  <img src="docs/art/lockup.svg" width="510" alt="ORIGAMI">
</p>

**ORIGAMI is a Python library for teaching a local language model a skill, checking what it broke, and deciding when your app should use it.** Your original model stays intact.

Say you're building an on-call bot. At 3 a.m., one word makes a big difference.

| Same alert, one change | What we want the bot to do |
|---|---|
| Mail server · **HIGH** severity | `page now` |
| Mail server · **LOW** severity | `log only` |
| Mail server · severity **missing** | Ask a human |

A model that always pages you gets half the first two examples right. It also wakes you up every night.

ORIGAMI checks whether the model gets **both sides of a change** right. That's what we mean by a *relationship*. You can also teach it which requests to leave for a human.

## Try it without a model

In a [fresh Python 3.11 or 3.12 environment](docs/START.md#install-and-open-the-workbench), run these two commands.

~~~sh
python -m pip install -U origami-local
origami evolve demo
~~~

You'll see two **recorded** training runs. Look for these lines.

~~~text
Incident alerts · recorded SmolLM2-135M
Final audit    128/128 correct    64/64 pairs    0/130 old answers lost
Forced on    128/128 correct    64/64 pairs    3/130 old answers lost
~~~

Same adapter, three extra mistakes when it's always on. **Choosing when to use a skill matters.** Run `origami ui` and open **Training → Evolve** to inspect the mistakes and see why the inventory example failed its checks.

## What changes inside the model?

- **Teach it.** Evolve trains a small, removable set of weights called a LoRA adapter. You supply examples, a way to check answers, and skills worth protecting. Evolve rolls back unsuccessful rounds and checks fresh examples before exporting.
- **Read it.** The inference tools can inspect the numbers inside a model as it reads text. For example, [Shelf Finder](examples/shelf_finder/README.md) uses those numbers to match “I need both hands free while filming” to **Tripod**, even when the query never names the tool. No training required.
- **Decide when to use it.** New in **2.0**, ORIGAMI can compare the adapter's answer with a prediction made from the original model's internal representations. Give it separate labeled examples, including requests to defer. It learns which approach works best for that task and can return `review`.

If you already use LoRA, the extra value is seeing exactly which old answers changed, testing what happens when the adapter is switched off, and keeping a failed update out of your app.

## Train your first adapter

The package includes a small, synthetic **HIGH / LOW** lesson. This downloads SmolLM2-135M and trains locally. No repo clone or API key required.

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --rehearsal adaptive --step-projection --out origami-runs/alerts
~~~

Open `origami-runs/alerts/index.html`. An **Export passed** result gives you an adapter and its report. **Export blocked** means the run failed a check. The report explains why, and your original model still works. Use a new output folder for each run.

Already have a compatible model? Replace `smollm2-135m` with its local directory and omit `--download`. [Check supported models and hardware](docs/DEVELOPER_GUIDE.md#set-up).

## Use it in Python

After a pass, run this in the same directory. Change `HIGH` to `LOW` and compare the answers.

~~~python
from pathlib import Path
from origami.evolve import load_verified

run = Path("origami-runs/alerts")
prompt = "Alert 92 on mail.\nSeverity: HIGH\nAction:"

with load_verified("smollm2-135m", run / "skill.safetensors", run / "report.json") as model:
    print("Original:", model.generate([prompt], original=True)[0])
    print("With routing:", model.generate([prompt])[0])
~~~

On our SmolLM2-135M run, switching one word gave us these answers.

| Severity | Original model | With ORIGAMI |
|---|---|---|
| HIGH | `1` | `page now` |
| LOW | `1` | `log only` |

This toy example makes the change easy to check. For a real alert with a reliable severity field, use a simple rule. A model gets more interesting when the request arrives as free text.

The two-label lesson alone doesn't teach a review queue. To handle missing or unsupported inputs, [teach review explicitly](docs/REVIEW.md) or [combine the two predictions in Python](docs/INTEGRATION.md#try-it-with-an-existing-evolve-run).

## Does combining them help?

On 713 held-out support requests, version 2.0 got **627 decisions right**. A classifier using the frozen model and the same calibration set got **618**. The combined approach fixed 24 mistakes and introduced 15. A simpler weighted blend tied it, and the frozen classifier reached **643** with more labeled data.

Using both models costs extra time and memory. [See the benchmark and reproduce it](docs/INTEGRATION.md#local-evaluation-on-support-requests).

## Bring your own data

| I want to… | Start here |
|---|---|
| Use my own CSV, JSONL or Hugging Face dataset | [Prepare a lesson](docs/LESSONS.md) · [Working build-bot example](docs/BUILDS.md) |
| Train from Python and choose which skills to protect | [Developer guide](docs/DEVELOPER_GUIDE.md) · [Notebook](examples/generative/Evolve.ipynb) |
| Inspect or steer a model without training | [PyTorch and MLX examples](docs/FIELD_GUIDE.md) |
| Learn a small decision rule that runs without the LLM | [Compiler example](docs/DEVELOPER_GUIDE.md#compile-a-relationship) |
| Inspect a disagreement or send it to review | [2.0 integration guide](docs/INTEGRATION.md) · [Runnable example](examples/generative/integrate.py) |

Training and the combined session use compatible dense PyTorch models. MLX supports frozen inference separately. Run your own checks before deployment. The audit can only measure the behaviors you test.

[API reference](docs/API.md) · [AI coding guide](llms.txt) · [Troubleshooting](docs/START.md#troubleshooting) · [Changelog](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE) · [Notices](NOTICE.md)
