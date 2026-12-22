# ORIGAMI Evolve

[Developer guide](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/DEVELOPER_GUIDE.md) · [API reference](https://github.com/severian42/ORIGAMI-AI/blob/main/docs/API.md) · [Python integration](https://github.com/severian42/ORIGAMI-AI/blob/main/examples/generative/custom_evolve.py)

**Teach your local language model a skill. See what it forgot.**

ORIGAMI is a relational intelligence library for pretrained language models. Evolve is its local training loop. Give it a task, a way to check answers and examples of skills to preserve. It practices, learns a removable LoRA adapter and compares it with the original model before allowing export.

**New in 1.9 · Don’t let one lucky retry run the lesson.** If a model only fixes “left” after a hint, it can practice “left” so often it forgets “right.” Evolve can now rehearse both sides together and show you exactly how often each source was used. Try `origami evolve run --model ./model --rehearsal adaptive --project --out practice`. [See the controls and limits](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/REHEARSAL.md).

**Give your model a review queue.** Show it requests that look familiar but belong elsewhere. Set an error budget, teach contrasting examples and inspect each changed answer locally. [Run the paired example and check the failure cases](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/REVIEW.md). After installing the Evolve extra, try `origami evolve init --review alerts.json` and `origami evolve run --lesson alerts.json --model ./model --out trial --predictions`.

[GitHub](https://github.com/severian42/ORIGAMI-AI) · [Installation](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/START.md) · [Prepare a dataset](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/LESSONS.md) · [Notebook](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/examples/generative/Evolve.ipynb)

## Two ways to start

**See the decisions offline.** The base install needs NumPy. Try a passing adapter and one that failed its checks.

~~~sh
python -m pip install -U origami-local
origami evolve demo
origami ui
~~~

Choose **Training → Evolve → Force adapter on** to see which older answers break when the switch is disabled.

**Train your own adapter.** Use a fresh Python 3.11 or 3.12 environment. This command explicitly downloads the small SmolLM2-135M base and trains on a bundled synthetic incident lesson.

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --out origami-runs/alerts
~~~

Open `origami-runs/alerts/index.html` in a browser. A passing audit exports `skill.safetensors`. A blocked run exits with code 2 and saves the results without an adapter. On success try changing HIGH to LOW.

~~~sh
origami evolve compare origami-runs/alerts --model smollm2-135m --text "Alert 92 on mail.\nSeverity: HIGH\nAction:"
~~~

For an existing dense model, use its local safetensors folder as `--model` and omit `--download`. Add `--check` to validate the lesson and tokenizer before training. Use a fresh output path per run.

## Bring your own examples

~~~sh
origami evolve prepare hf://stanfordnlp/sst2 --download --prompt sentence --answer label --labels negative positive --template "Review: {text}\nSentiment:" --out reviews.json
origami evolve run --model smollm2-135m --download --lesson reviews.json --out origami-runs/reviews
~~~

Or use a local JSON array, JSONL, CSV, Parquet file or saved dataset. The starter importer expects at least 48 distinct short-answer prompts. Use `--pair` for real contrasts. Inspect the lesson and replace synthetic protection examples with skills you care about. For flexible answers use a [trusted Python verifier](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/EVOLVE.md#bring-a-real-task).

## What Evolve checks

The retained model supplies the next round of attempts. A verifier, geometric screening, protected rehearsal, rollback and a separate final audit bound this recursive self-improvement loop. The base stays frozen. Routing can preserve older behavior by bypassing the adapter.

On a synthetic alert task with eight teaching examples, SmolLM2-135M solved 64 of 64 changed pairs on two seeds. On inventory orders, direct prompting won. On SST-2 validation the trained adapter got 669 of 872 correct, compared with 662 for eight-shot prompting, at extra training cost. A general advantage remains unproven.

[Results and controls](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/EVOLVE.md#what-happened) · [SST-2 counts](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/benchmarks/evolve-sst2.json)

Evolve training supports compatible dense PyTorch Llama, Mistral, Qwen2 and Qwen3 decoder layouts. Use CPU, CUDA or Apple MPS. The local training studies used MPS. For frozen inference, activation steering and receiver analysis, see [PyTorch and MLX tools](https://github.com/severian42/ORIGAMI-AI/blob/v1.9.0/docs/FIELD_GUIDE.md). MLX training, GGUF and quantized training are outside this release.
