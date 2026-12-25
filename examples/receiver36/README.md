# Reproduce the 3.6 receiver study

[User guide](../../docs/RECEIVER36.md) · [Results and limits](../../docs/RECEIVER36_RESULTS.md)

## A quick start

The installation includes the public classes. The examples and scripts here live in the matching source checkout. `demo.py` uses deterministic, invented logits. `local.py` works on a supported local checkpoint. It creates synthetic queue-routing requests, tries the public controller, scores fresh requests and verifies restoration.

~~~sh
python examples/receiver36/demo.py
python examples/receiver36/local.py "$MODEL" --backend mlx
# Or with a local Hugging Face directory
python examples/receiver36/local.py "$MODEL" --backend hf --device cpu
~~~

[The illustrated control](../../docs/art/receiver36.svg) uses the same invented slot bias as the offline demonstration. The two backends implement the same protocol. Different model files, initialization and arithmetic can lead to different choices. The tiny task checks wiring, cost and fallback. It cannot measure general intelligence.

## Data and full training

Use a private working directory, an Apple Silicon GPU and full local checkpoints of Qwen3-1.7B and SmolLM3-3B. Set `QWEN` and `SMOL` to these directories. Generate `public/course.json` following the first section of the [3.4 example](../mastery/README.md). Set `COURSE` to the directory containing that file. This requires only the data preparation steps. Point `RAW` to the directory holding these six [digest-checked Parquet files](../../src/origami/benchmark/panel.py).

| Source | Dataset path for each of train and validation | Local filename |
|---|---|---|
| [GLUE](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c) | `sst2/{split}-00000-of-00001.parquet` | `sst2-{split}.parquet` |
| [GLUE](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c) | `mrpc/{split}-00000-of-00001.parquet` | `mrpc-{split}.parquet` |
| [SuperGLUE](https://huggingface.co/datasets/aps/super_glue/tree/3de24cf8022e94f4ee4b9d55a6f539891524d646) | `rte/{split}-00000-of-00001.parquet` | `rte-{split}.parquet` |

Start at the repository root. No study script downloads data, modifies base weights or sends inputs to external services. Local files include model deltas, scores and copies of the source prompts. Keep them separate from the checkout.

~~~sh
set -eu
umask 077
python -m pip install ".[apple]" pyarrow
D="$PWD/examples/receiver36"
mkdir "$HOME/receiver-study"
cd "$HOME/receiver-study"
python "$D/panel36.py" "$COURSE" "$RAW" cases
python "$D/trial36.py" "$QWEN" cases smoke-q3 --smoke
python "$D/trial36.py" "$SMOL" cases smoke-s3 --smoke
python "$D/trial36.py" "$QWEN" cases q3
python "$D/trial36.py" "$SMOL" cases s3
~~~

The builder handles answers. It writes training and development separately from final prompts and their key. The training loop uses the first file, learning from teaching labels and measuring development results. A smoke run executes a real sweep on each task and checks frozen prefix caching against full model calls. Every full job stores three checkpoints. Completed jobs with matching input and model IDs can be skipped. Move incomplete directories out of the run tree before resuming. Start a fresh experiment when changing the implementation.

## Decide, seal, decode and count

~~~sh
python "$D/lock36.py" .
python "$D/lock36.py" . --verify
python "$D/decode36.py" "$QWEN" q3 .
python "$D/decode36.py" "$SMOL" s3 .
python "$D/report36.py" . > results.json
python "$D/tables36.py" results.json > tables.md
python "$D/verify36.py" . --raw "$RAW"
python "$D/live36.py" "$SMOL" .
~~~

The selector reads candidate development results in chronological order. It locks checkpoint identities, template indices and fitted readouts before test inference. `decode36.py` checks the recorded choice hash, reloads each distinct required checkpoint, reproduces development logits and compares sample batches with uncached model calls. Generalization scoring opens the key only after every panel has predictions. `verify36.py` recomputes predictions and counts with separate grading code, checks the input option ordering and adapter hashes. `live36.py` is a regression for one observed early exit on SmolLM3. It provides a training iterator that raises on first access. The script compares its decision to the sealed prefix replay. An error means that exact early exit failed to reproduce in your environment.

This optimized runner uses cached frozen layers and a fixed set of protected completions. The public API uses ordinary full forwards and accepts optional in-task protected pairs. Both call the same controller. The study times are not throughput promises for the public wrapper.

`results.json` reports macro accuracy, matched intervals, action counts, aggregate work and protected losses, with per-seed details under `cells`. Accuracy and differences are fractions. A difference of 0.02 means two percentage points. Fingerprints check local consistency and cannot establish external independence or pretraining contamination.
