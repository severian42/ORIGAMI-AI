# Train and inspect a local model on Apple Silicon

Use a Mac with Metal access and native arm64 Python. The tested combination is Python 3.12, MLX 0.32.5 and mlx-lm 0.32.2. Use a fresh virtual environment. For a local release candidate, replace the package name in the install command with the path to the wheel and keep the extras, for example `"/path/to/origami_local-2.4.0-py3-none-any.whl[apple]"`.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "origami-local[apple]"
python -m pip check
origami model discover
~~~

`[apple]` covers training, Compiler fitting, frozen inference and serving. Add `[apple,data]` for Hugging Face Datasets. `[apple,evolve]` adds PyTorch if you want both engines. Keep older research extras that require Transformers 4 in a separate environment. No model downloads or checkpoint Python execution are needed for the local workflow.

## Teach Omni a stock code

Use the original **LFM3-Omni-2B-MLX-8bit** folder. Only the text decoder participates. The reader selects the language tensors in memory and checks the full checkpoint identity when mounting a skill. It writes no second checkpoint. Image, audio, speech and video inputs are outside this path.

~~~sh
MODEL="/path/to/LFM3-Omni-2B-MLX-8bit"
origami evolve init --omni stock.json
origami evolve run --backend mlx --model "$MODEL" --lesson stock.json --check
origami evolve run --backend mlx --model "$MODEL" --lesson stock.json --out stock-run --predictions
~~~

Open `stock-run/index.html`. With this exercise, empty means RED and full means BLUE. Look at **both correct** within each pair, then the **copy** and **math** checks. Compare routed and forced results. Check the number of complete verified pairs that actually entered rehearsal. A high score alone cannot establish that recursive practice helped.

The runnable example deliberately changes wording across the five roles. It still uses a single synthetic rule and repeated templates. In a local development check the text tower went from 0 to 23 correct answers on 24 inventory requests, with 11 of 12 pairs correct and no losses on 16 protected requests. A classifier fitted to frozen states reached 24/24 with the exercise calibration panel but only 12/24 with separately worded calibration data. [Confirm changes independently](INTEGRATION.md#confirm-a-change-of-receiver). This is a smoke test, with no claim of superior accuracy or general preservation.

Exit status 2 means a completed audit blocked export. Keep the base. Exit 1 means a setup or input error. Use a fresh output directory each time. `--predictions` writes private prompts and responses, including protected examples. Leave it off when you do not need those records.

### Serve only after an accepted audit

~~~python
from origami.evolve import load_verified, omni_prompt
from origami import from_pretrained

model = "/path/to/LFM3-Omni-2B-MLX-8bit"
prompt = omni_prompt("Inventory Z91. The bin is empty. Return just the depot code.")
with load_verified(model, "stock-run/skill.safetensors", "stock-run/report.json") as skill:
    print(skill.generate([prompt], original=True), skill.generate([prompt]))
    print(skill.route([prompt]))

with from_pretrained(model, backend="mlx") as frozen:
    scores = frozen.score_choices("Choose one:", [" A", " B", " C"])
    print(scores["choice"], scores["candidates"])
~~~

Use `EvidenceSession(model, "stock-run", backend="mlx")` with [independent calibration examples](INTEGRATION.md) for a combined classifier. Allow memory for two decoders. Keep new calibration data separate from Evolve's calibration and evaluation sets. If your decision depends on the vote of a second reviewer, start with [ConsensusGate](INTEGRATION.md#does-a-verifier-help).

### Ask the frozen agent in a batch

~~~sh
printf '%s\n' '{"id":"demo","question":"The crate was full yesterday. It is empty today. Current state?","choices":["empty","full"]}' | origami-agent "$MODEL" --backend mlx --batch
~~~

## Try a custom review queue

[Run the inventory review example](../examples/generative/omni_review.py) from a checkout. It teaches two codes, tests unseen ambiguous wording, compares two orderings with a shared prompt formatter and reports errors by class, including newly deferred correct decisions. It runs the audit even when the adapter will be blocked. The output is private.

~~~sh
python examples/generative/omni_review.py "$MODEL" stock-review
~~~

**Read the trace carefully.** An original completion of `None` can mean no stop within budget. Check the route and action to distinguish that from intentional review. Eligible pairs are candidates for rehearsal. Archive draws count individual rows actually used, including repeated draws. Two eligible pairs can supply zero training rows.

## Bring your own lesson

- `origami evolve init --omni` shows the raw prompt format. Evolve accepts exact **text**, including role delimiters. Use `stop="eos"` for the Omni chat format. For another model, use its actual turn markers, no duplicate BOS and the correct stop budget. Count the stop token too. No automatic truncation.
- Use `prepare(records, pair="pair_id", family="source_id", protect=my_lesson)` or `origami evolve prepare rows.jsonl --pair pair_id --family source_id --protect guards.json`. Hold out complete situations, authors, devices or equivalent phrases. Build a common group ID for linked examples. Each pair belongs to one family. Select complete families before the row limit. The minimum of five families is a structural requirement. Prefer many more. The split can round teaching counts up. Inspect the result.
- Replace every protected skill, anchor and out-of-domain example with independently labeled cases from your own workload. `family` controls only the supplied target rows. It cannot infer semantic overlap or check authorship. For ambiguous cases **inside** the task, supply the separate unsupported train, calibration and test panels described in [Review](REVIEW.md). Treat unresolved cases as human decisions.
- If you see zero correct protected baselines, verify the answer format and stop rule on development examples. Preserve the acceptance threshold. A validated skill is bound to its checkpoint, backend, settings, weights and audit. Never interchange MLX and PyTorch adapter files.

## What runs where

| Path | Native coverage and limits |
|---|---|
| MLX with no PyTorch | MLX backbone, cache, gradients, projection adapters, AdamW, scoring, generation and Compiler optimization. Python and NumPy handle sampling policy, geometry statistics, gates and reports. |
| MLX checkpoints | LFM3 and LFM3-Omni text, including the tested 8-bit affine layout. Base quantization stays fixed. Trainable factors use float32. Dense SmolLM2 and SmolLM3 are supported. |
| Standard dense safetensors | Llama, Mistral, Qwen2 and Qwen3 with compatible full-attention layouts, tokenizer.json and ordinary output heads. Mistral requires an attention window of at least 4096 or full attention. Unusual RoPE layouts, custom code and arbitrary quantization schemes are outside this matrix. |
| PyTorch | `backend="hf"` on CPU, MPS or CUDA. Dense checkpoints. The older experimental AdaptiveTrainer, GenerativeTrainer, standalone grokking optimizers and third-party PEFT integrations remain separate PyTorch research APIs. |

### Parity contract

Both engines use the same discovery and verification policy, prism screening, archive refresh, legacy/uniform/paired/adaptive rehearsal, shared-prefix contrast, protected answer CE, KL and paired drift, projection budgets, scope, unsupported calibration, rollback, report validator and export refusal. MLX uses native safetensors via NumPy. Each branch has its own artifact format. Dense attention adapters target Q, V, O and two feed-forward projections. LFM3 convolutional blocks use their input and output projections plus two feed-forward projections. The effective update is `2 B A`. The code measures its Frobenius norm without materializing that matrix.

Random draws, low precision, native kernels and cache grouping differ. Numerical agreement on a common fixture is testable. Bitwise equality of arbitrary runs is not guaranteed. Short training sequences have causal right padding for MLX attention gradients. Tokens in the padding carry no training labels. MLX decode uses equal-length batches for recurrent caches and counts the full token budget.

Run `ORIGAMI_TEST_METAL=1 python -m pytest -q tests/test_apple_evolve.py` in a checkout with `[apple,evolve,test]`. With `ORIGAMI_TEST_OMNI` set to the local folder, this also runs an actual training, verification, reload, combined session and tamper check. Use the same command in an Apple-only environment to skip cross-framework comparisons.

The weight limit defaults to 4 decimal GB per decoder. It cannot cap total memory used by training, caches or other processes. Reduce batch, depth or answer length before raising the limit. A missing `mlx` import requires the Apple extra. A Metal failure needs a usable GPU session. If a sandbox blocks access, use a local Terminal with Metal access. MPS selects PyTorch.
