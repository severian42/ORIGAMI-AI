# From your dataset to a local adapter

[Add unsupported examples, paired training, per-class thresholds and private prediction replay](REVIEW.md).

Install `python -m pip install -U "origami-local[evolve]"` in a fresh Python 3.11 or 3.12 environment. Use `origami evolve demo` for two offline reports. See [Evolve](EVOLVE.md) for the algorithm.

**Teaching budget.** `--limit` sets how much source data to read. `--teaching-rows` sets how many selected rows become supervised examples (default 8). The [split example](INTEGRATION.md#choose-the-teaching-budget) shows the same control in Python.

**Hold out the situation, not just an ID.** Use `--family source` or `family="source"` to isolate related target examples across all five roles. [Split rules and limitations](APPLE.md#bring-your-own-lesson).

## One small, editable file

~~~sh
origami evolve init lesson.json
origami evolve run --lesson lesson.json --model ./my-model --check
origami evolve run --lesson lesson.json --model ./my-model --out origami-runs/first
~~~

The included lesson teaches two actions on synthetic alerts. You can skip `init` and `--lesson` for the same built-in task. To download a small model, replace `./my-model` with `smollm2-135m --download`. Use a local safetensors folder or a cached Hub ID to stay offline. `--download` authorizes the indicated Hub request. Use `--revision` to pin it.

The check loads the model and validates formatting, role separation and token limits. It performs no optimizer step and cannot tell whether the model already answers protection checks correctly. Generation uses raw completions. Format chat models with their own template. Use [native MLX](APPLE.md) on Apple Silicon. Training also supports dense PyTorch Llama, Mistral, Qwen2 and Qwen3 layouts. The example was trained on SmolLM2-135M on MPS. Qwen2.5-0.5B passed local input checks. Size and hardware affect memory. `--max-weight-gb` defaults to 4 and only guards estimated weight storage.

## Prepare a lesson from records

~~~sh
origami evolve prepare my.jsonl --prompt question --answer response --pair case_id --out support.json
~~~

Each source record needs a text prompt and expected answer. The optional pair column links two versions of a question with **different** correct answers.

~~~json
{"case_id":"a","question":"Service A is offline. Next step?","response":" page now"}
{"case_id":"a","question":"Service A is online. Next step?","response":" log only"}
~~~

Supply at least 48 unique records. The importer takes the first `--limit` rows, default 128, maximum 1,024. It shuffles complete groups with a fixed seed, default 42. At 128 independent examples the result is 62 practice prompts, 8 supervised examples, 16 calibration rows, 21 validation and 21 final checks. With pairs the counts are 64, 8, 16, 20 and 20. Cutting a pair in half fails preparation. Without IDs the importer sets the pair floor to zero for the new task and uses individual supervision. Older training anchors still use pairs.

This is a starter split of one source. No stratification, semantic deduplication or document grouping is implied. Preserve official evaluation data and group related customers, source documents, paraphrases and templates yourself. Check label coverage in each split. For predefined role boundaries edit the generated file directly. The same normalized prompt or token sequence cannot occupy two roles.

| JSON field | Purpose |
|---|---|
| `discover` | Prompts for self-practice. The CLI uses their answers for exact verification. |
| `lessons` | Explicitly supervised examples. Use genuine pairs or independent examples with `min_pairs` set to zero. |
| `calibration` | At least 12 separate valid responses used to measure unusual hidden states. |
| `anchors` | At least six old-skill pairs that differ in the required answer, used for rehearsal. |
| `validation` | A `target` list and named old-skill lists used to keep or reverse each round. |
| `test` | Disjoint final examples for the same skills. A failing check blocks export. |
| `scaffold` | Optional worked text prefix on retries. Never put test prompts here. |
| `settings` | [EvolveConfig](API.md#configuration) fields. The starter uses the invariant option. Imported datasets default to replay. |

The CLI checks exact stripped text. Include leading spaces where the tokenizer expects them. The default prepared lesson uses 16 generated tokens and a newline stop. For longer answers edit `settings.tokens` and use `settings.stop` of `eos` for multiple lines. Responses must fit including the stop. For free-form text, use the [Python verifier interface](DEVELOPER_GUIDE.md#bring-a-verifier) and a scoring procedure that fits the task.

**Choose what must survive.** Start with `origami evolve init protection.json`. Replace its anchors and the non-target lists in validation and test. Then supply `--protect protection.json` during preparation. Otherwise you are checking only the synthetic capabilities supplied with the package. Each protected group needs at least one correct original answer. Include both nearby tasks that share vocabulary and unrelated tasks. Count lost answers and force the adapter on to test how much work routing is doing.

## Hugging Face and Python

~~~sh
origami evolve prepare hf://stanfordnlp/sst2 --download --split train --prompt sentence --answer label --labels negative positive --template "Review: {text}\nSentiment:" --out reviews.json
origami evolve run --model smollm2-135m --download --lesson reviews.json --out origami-runs/reviews
~~~

`--labels` maps integer IDs in order. `--template` replaces one literal `{text}`. Use `--subset` for a named Hub configuration. The loader streams one source split. The sample limit bounds selected rows, while underlying files and cache usage can be larger. For offline preparation use a local JSON array, JSONL, CSV, Parquet or a single split saved with `Dataset.save_to_disk`.

You can pass a Hugging Face Dataset or a generator directly. Adapt nested columns or apply your model's chat template here.

~~~python
from datasets import load_dataset
from origami.evolve import prepare, save_lesson

rows = load_dataset("stanfordnlp/sst2", split="train", streaming=True)
lesson = prepare(rows, prompt="sentence", answer="label",
                 labels=["negative", "positive"],
                 template="Review: {text}\nSentiment:", limit=128)
save_lesson(lesson, "reviews-python.json")
~~~

Treat all generated lessons, adapters and outputs as private. They can contain source examples, labels, skill names or learned information. The standalone HTML uses local assets and embeds aggregate scores. Review files before sharing. Never execute model-generated code in the training process.

## Read the result

| Exit | What to do |
|---|---|
| 0 | For a training run inspect `index.html`, `report.json` and `skill.safetensors`. Run `compare` with the same base. |
| 1 | Fix the reported input, environment or training error. Use a fresh output path. |
| 2 | A completed audit can block an adapter. See the actual reasons in the report. Argument errors also use 2 and print help. |

~~~sh
origami evolve compare origami-runs/reviews --model smollm2-135m --text "Review: A delight from start to finish.\nSentiment:"
~~~

A routed decision is an estimate of task membership. It may apply the wrong skill. Keep the original available. A missing stop returns null. Report and adapter checks catch mismatches. They cannot detect fabricated evidence. Load only trusted local files.

## Check the official validation split

The 21-row check from the training split is a gate. For a separate check, train the sentiment recipe above. From a [matching checkout](https://github.com/severian42/ORIGAMI-AI/tree/v2.5.0), run the following once.

~~~sh
python examples/generative/evaluate_sst2.py --model smollm2-135m --lesson reviews.json --run origami-runs/reviews --download-validation
~~~

Use `--parquet path/to/validation.parquet` instead for local data. This checks overlap against the lesson, evaluates exact stopped completions and writes `sst2-validation.json`. Use the same lesson and adapter. The script expects the English Stanford SST-2 column layout and the prompt format above.

| SmolLM2-135M on 872 reviews | Correct | Valid labels | Padded decode positions | Seconds |
|---|---:|---:|---:|---:|
| Plain completion | 0 | 0 | 56,912 | 22.7 |
| Eight demonstrations | 662 | 872 | 165,040 | 28.0 |
| Evolve, replay policy | 669 | 871 | 56,912 | 23.5 |

The plain prompt failed to elicit the requested format. It cannot measure latent sentiment ability. Evolve corrected 96 and lost 89 relative to eight-shot prompting, a net gain of 0.80 percentage points. A paired bootstrap over reviews gave a descriptive 95% interval of −2.29 to +3.90 points, using 10,000 draws and seed 42. This does not establish superiority. Positions include batch padding and fixed generation allowance. They are neither exact FLOPs nor wall time.

The adapter used the first 128 training records and access to a label verifier, including eight supervised rows. It ran 72 updates and generated 407 candidates. Setup, fit and internal audit took an additional 56.3 seconds. The prompt comparator used just the eight examples. This single-seed MPS example demonstrates the installed workflow at different costs. The validation set appeared in prior project work. No hyperparameters were tuned on this comparison. It is not a leaderboard result. See the [record with model and training dataset revisions](../benchmarks/evolve-sst2.json).
