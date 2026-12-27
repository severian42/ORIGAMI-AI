# NEXUS 1.4 · Reordering the record

Install the local source alpha on Apple Silicon. Provide a local dense SmolLM3-3B or Qwen3-1.7B checkpoint with tied embeddings. Use fresh private folders for each run. All model operations use MLX.

```sh
python -m pip install '.[apple]'
python examples/disentangle14/demo.py "$MODEL" "$PRIVATE/demo" --steps 32
```

The demo learns role and ordinal questions together, screens a candidate on new prompts and inspects activations. A failed screen is an informative result. It always returns to the base. See [the guide](../../docs/DISENTANGLEMENT.md) for the math and controls.

## Reproducing the complete comparison

This is optional, takes substantially longer and saves local task content, scores, model activations and adapters. Use a private directory, preserve run files and avoid concurrent GPU jobs. Supply local SQuAD 2.0 training JSON in `SQUAD`, and `ARC-Easy-validation.parquet`, `ARC-Challenge-validation.parquet` and `copa-validation.parquet` in `DATA`. Install `pyarrow` for that step. The library does not download models, datasets or code for this experiment. Use local absolute paths and set `RUN`, `QWEN` and `SMOL`.

```sh
set -eu
scripts=examples/disentangle14
mkdir -p "$RUN/tune"
python "$scripts/fit.py" "$RUN" qwen "$QWEN" tune
python "$scripts/fit.py" "$RUN" smol "$SMOL" tune
python "$scripts/fit.py" "$RUN" qwen "$QWEN" final
python "$scripts/fit.py" "$RUN" smol "$SMOL" final
python "$scripts/fit.py" "$RUN" > "$RUN/history.lock"
python "$scripts/challenge14.py" "$RUN" qwen "$QWEN" "$DATA" "$SQUAD"
python "$scripts/challenge14.py" "$RUN" smol "$SMOL" "$DATA" "$SQUAD"
python "$scripts/recount14.py" "$RUN"
python "$scripts/explore14.py" "$RUN"
```

The first two commands for fitting compare two learning rates for each method. The main jobs use two fresh seeds and 224 steps. The audit rejects incomplete histories or mismatched training exposure. Wait until the two training stages and sealing finish before scoring. Use `STOP` at the run root to pause at a job boundary. Preserve any incomplete run separately and repeat that job in a fresh folder. Do not edit completed files. Open `Order.html` locally to compare the individual prompts, responses and activation replays.


## Optional checks after scoring

```sh
python "$scripts/readout14.py" "$RUN"
python "$scripts/surface14.py" "$RUN" qwen "$QWEN"
python "$scripts/surface14.py" "$RUN" smol "$SMOL"
```

The first command recomputes fixed-name score corrections offline from the saved role and ordinal margins. It requires all eight rows per task and compares restricted two-name answers. The second experiment crosses field order with a change of vocabulary on the same candidate weights. It performs extra model forwards with no new training. These two checks were designed after inspecting some primary answers and are exploratory.
