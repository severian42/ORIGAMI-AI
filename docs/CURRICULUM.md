# Intrinsic Relational Curriculum · Evolve 3.3

If a robot walks north and twice east, it ends up northeast. If it then walks west, it **still** ends up northeast. An answer like “northeast” can lose information that the next decision needs.

`RSI.curriculum` lets you teach **what the answer is** and **how examples should relate inside the model**. It trains reversible low-rank adapters. At inference the model gets the ordinary prompt. The map, paths and curriculum stay with the trainer.

**Experimental.** Use this to test a hypothesis about a skill. Keep a plain training control. Better alignment alone is insufficient evidence of better answers. [Two-model results](CURRICULUM_RESULTS.md) · [Loss and sampler](../src/origami/evolve/curriculum.py) · [API](API.md)

## Start with an existing lesson

Install the matching checkout with `python -m pip install ".[apple]"` for MLX or `python -m pip install ".[evolve]"` for Hugging Face and PyTorch. A [complete Evolve lesson](LESSONS.md) supplies calibration, independent validation and test questions, plus examples of old skills to preserve. In the example below, those questions must concern the same navigation task with different scenarios.

~~~python
from origami import RSI

directions = {"E": [1, 0], "N": [0, 1], "NE": [1, 1], "W": [-1, 0]}
rows = [
    dict(prompt="Face north. Move east. Displacement code?", answer="E",
         pair="short", stage=1, path=["E"]),
    dict(prompt="Face north. Move west. Displacement code?", answer="W",
         pair="short", stage=1, path=["W"]),
    dict(prompt="Move northeast, then east. Displacement code?", answer="NE",
         pair="long", stage=2, path=["NE", "E"]),
    dict(prompt="Move northeast, then west. Displacement code?", answer="N",
         pair="long", stage=2, path=["NE", "W"]),
]

lesson = RSI.from_json("navigation.json").lesson()
task = RSI.curriculum(lesson, rows=rows, coordinates=directions)
print(task.inspect())
result = task.run(model_path, out="path-run", backend="mlx", records=True)
print(result["accepted"])
print(result["report"]["rounds"][0]["training"]["curriculum"])
print(task.verify_run("path-run"))
~~~

Use `backend="hf"` for PyTorch. The four rows illustrate the contract. Real training needs enough varied pairs to prevent a shortcut. Provide the **whole** teaching split in `rows`. Save a compiled lesson with `origami.evolve.save_lesson(task.lesson(), "compiled.json")`. Keep files private because they contain questions and answers. Supply any separate transfer panels explicitly. `lesson()` copies only the primary task.

### Choose what ought to survive

| Input | First example of stage 2 | Second example of stage 2 |
| --- | --- | --- |
| Prompt to the model | Northeast, then east | Northeast, then west |
| Correct answer for the decoder | NE | N |
| Teaching target with `path` | (2, 1) | (0, 1) |
| Teaching target if `path` is omitted everywhere | (1, 1) | (0, 1) |

- `coordinates` maps 2–128 stripped answer or relation names to equal-width vectors of 1–16 finite numbers. Each answer must have an entry. Components and sums must fit ±10,000. Use compact values. Both vectors and their stage must fit the Evolve pair identifier limit of 100 characters.
- Give each linked pair two **different** verified answers and distinct vectors at the same integer stage (0–99). A pair should change one decisive fact. Supply 4–4,096 teaching rows. A single pair has trivial centered geometry. Keep the order inside each compiled pair intact.
- `path` is optional across the entire dataset. Each path is a list of 1–64 keys. Its vector is their sum. Addition is commutative. Do not encode an order-sensitive process as a sum. No model or parser checks that a path is true. Validate it externally.
- The first pass of **each round** samples pairs in stage order. Subsequent passes shuffle all pairs together. The final batch may cross a stage boundary. Set `steps * batch >= len(rows)` for at least one complete sweep. Check `distinct` against `pairs` in the receipt.
- `RSI.curriculum` selects supervised paired training with search off and defaults to two adapted blocks, target preservation and step projection. Set a compatible rank and depth for your checkpoint. It cannot be combined with search, format training, interference control or an extra counterfactual penalty. The existing validation and export gates remain active.

## Try the complete example

From the checkout, download the pinned public [StepGame files](https://huggingface.co/datasets/michaelszx/StepGame/tree/6d859381dfd518cae3f073b268aaa323bf4dcf04) once. You can also place the pinned `train.jsonl` and `test.jsonl` in `raw` and omit `--download`. The data are absent from the package.

~~~sh
python examples/curriculum/prepare.py raw cases --download
python examples/curriculum/audit_sources.py raw cases
python examples/curriculum/build_task.py cases lesson.json --arch q3
origami rsi inspect lesson.json
origami rsi run lesson.json --model "$MODEL" --out first-run --backend mlx --records
origami rsi verify lesson.json first-run
~~~

Use `--arch s3` for the SmolLM3 template. `MODEL` points to a compatible local checkpoint. The example uses small illustrative old-skill panels. Replace these with representative protected skills. Exit status 2 from a completed blocked run is a normal outcome. Keep the original model. `verify` checks consistency of the supplied records. It does not attest the truth of the labels.

This workflow checks full stopped responses and promotion. The research comparison separately measures raw first tokens before gating, with new fits and no exports. If choosing between objectives, lock the choice on development cases before a single final audit. Running the final test repeatedly to choose an objective leaks its answers into the decision.

## What happens inside the model?

1. Evolve takes the residual vector entering the final decoder block at the last prompt position. In a causal decoder this position cannot attend to later answer tokens. The ordinary answer loss still trains on the full answer and stop token.
2. For each row, divide that residual by its root mean square with a small numerical floor. Stack the rows into `H`. Stack the verified coordinates into `T`. Subtract each column's batch mean from each matrix.
3. Form two small example-by-example matrices `K = H Hᵀ` and `L = T Tᵀ`. Penalize `1 − ⟨K,L⟩ / (√(‖K‖² + ε) √(‖L‖² + ε))` with Frobenius norms and `ε = 10⁻¹²`. This is a regularized form of centered linear kernel alignment. A rotation of all features preserves the comparison. A high score does not specify unique internal axes or prove an addition algorithm.
4. Add `geometry_weight` times that penalty to the ordinary Evolve training objective. Only upstream adapters receive a gradient from the hidden penalty. The last block still learns through the answer and preservation losses. Each batch needs small square matrices and an extra backward path. No separate model is needed.

| `objective` or `--curriculum` | Training signal beyond the standard losses |
| --- | --- |
| `shuffle` | None. Shuffle every sweep. |
| `staged` | None. Start in stage order. |
| `category` | Match hidden geometry to one-hot answer identity. |
| `output` | Match geometry of first-position logits for the initial answer tokens present in the batch. Use distinct single-token answers for this comparison. |
| `intrinsic` | Match the input to the final decoder block to the declared coordinates. |

All five collect the same hidden alignment diagnostic. `geometry_weight` ranges from 0 to 10 and defaults to 2. The receipt reports averages across training batches. They depend on the batch composition and are unsuitable for ranking independently sampled curricula.

## Inspect what a different receiver could use

Read out a new set of prompts without including answers. For a verified, unscoped fold, repeat with `origami.evolve.load_verified` in place of the fresh model. Keep the states private.

~~~python
from origami import Evolve, EvolveConfig
from origami.evolve import predict_coordinates

with Evolve(model_path, config=EvolveConfig(depth=2),
            backend="mlx", max_weight_gb=8) as model:
    bank = model.relation_states(primitive_prompts)
    query = model.relation_states(new_prompts)
    estimates = predict_coordinates(bank, primitive_xy, query)
~~~

`relation_states` returns a matrix with one row per prompt, before the last decoder block. Use `original=True` for a frozen reference. Adapted measurement is unavailable for a blocked audit or routed fold. The method bypasses generation and should be used in an exclusive session. `predict_coordinates` fits a centered linear ridge readout on the labelled primitive states, with the penalty scaled by the mean centered Gram diagonal. It accepts up to 1,024 rows per panel. Evaluate the predictions on independent compositions and compare with shuffled primitive targets. This is a diagnostic receiver with additional supervision. The model's own generated answers are a separate test.
