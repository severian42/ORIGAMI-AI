# ORIGAMI

**Teach a local language model a skill, check what it broke, and decide when your app should use it.**

Imagine an on-call bot. A **HIGH** alert should page someone. A **LOW** alert should only go in the log. If you change that one word, does your model change its answer? Can it still copy the incident number?

ORIGAMI tests both sides of that change. Evolve trains a small, removable LoRA adapter and checks it against the original model before export. The base weights stay intact.

## Try the demo without a model

Use a fresh Python 3.11 or 3.12 environment.

~~~sh
python -m pip install -U origami-local
origami evolve demo
~~~

You'll see two recorded runs. In the alert example, the model gets all 64 pairs right. Forcing the adapter on for every request breaks three older answers. Routing preserves all 130 previously correct answers in that check.

Run `origami ui` and open **Training → Evolve** to inspect the decisions.

## Train the alert example locally

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --rehearsal adaptive --step-projection --out origami-runs/alerts
~~~

Open `origami-runs/alerts/index.html`. If export passes, keep `report.json` and `skill.safetensors` together. If it fails, read the report and keep the original model. Use a fresh output folder for each run.

## What's new in 2.0?

- Compare an adapter's answer with a prediction from frozen model states. Use separate labeled requests to learn when to use each signal and when to ask a human.
- Set `--teaching-rows` to choose how many examples the model learns from directly. The default is eight.
- Choose `on_error="review"` to queue requests when a verified adapter can't load.

On 713 support tickets, the combined approach got 627 decisions right. That tied a tuned weighted blend. A frozen classifier with more labeled data got 643 right. Running both models costs extra time and memory.

[See the Python example and benchmark](https://github.com/severian42/ORIGAMI-AI/blob/v2.0.0/docs/INTEGRATION.md) · [Use your own data](https://github.com/severian42/ORIGAMI-AI/blob/v2.0.0/docs/LESSONS.md) · [Developer guide](https://github.com/severian42/ORIGAMI-AI/blob/v2.0.0/docs/DEVELOPER_GUIDE.md) · [API](https://github.com/severian42/ORIGAMI-AI/blob/v2.0.0/docs/API.md)

Training and the combined session use dense PyTorch models. For frozen inference without training, see the [PyTorch and MLX guide](https://github.com/severian42/ORIGAMI-AI/blob/v2.0.0/docs/FIELD_GUIDE.md).
