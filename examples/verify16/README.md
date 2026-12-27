# Before you change a model’s answer

Use the [developer guide](../../docs/VERIFICATION16.md) for the short API and the meaning of each signal. This is an Apple MLX research example for a **local, dense** SmolLM3-3B or Qwen3-1.7B. Use a fresh private directory for outputs. The package contains no model, dataset or approved calibration.

~~~sh
python -m pip install '.[apple]'
mkdir -p "$PRIVATE"
python examples/verify16/demo.py "$MODEL" "$PRIVATE/thresholds.json"
~~~

The quick example exercises calibration, reopening and inspection on a small subset. Add `--full` to fit the complete local role calibration. An abstention is possible. Your input needs two facts with one standalone letter code each and a question asking for one of those codes. The verifier generates auxiliary inputs internally. The base model is frozen throughout.

## Reproduce the comparison

This optional study takes longer. It uses the prior [1.5 study](../correction15/README.md) for the old policy and sentence exclusions. Set `PREVIOUS` to that private directory, `WINO` to a local WinoGrande validation parquet with sentence, option1, option2 and answer columns, `QWEN` and `SMOL` to local model directories and `RUN` to an unused directory. Install `pyarrow` for the parquet reader. The library does not download weights or datasets. Logs, decoded outputs, scores and benchmark text remain private.

~~~sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
scripts=examples/verify16
mkdir "$RUN"
python "$scripts/acquire16.py" "$RUN" qwen "$QWEN" calibration
python "$scripts/acquire16.py" "$RUN" smol "$SMOL" calibration
python "$scripts/freeze16.py" "$RUN" "$WINO" "$PREVIOUS"
shasum -a 256 "$RUN"/*.json "$scripts"/*.py > "$RUN/lock"
python "$scripts/acquire16.py" "$RUN" qwen "$QWEN" evaluation
python "$scripts/acquire16.py" "$RUN" smol "$SMOL" evaluation
shasum -a 256 -c "$RUN/lock"
for key in qwen smol; do
    python "$scripts/score16.py" "$RUN" "$PREVIOUS" "$key"
    python "$scripts/ablate16.py" "$RUN" "$key"
done
python "$scripts/live16.py" "$RUN" "$PREVIOUS" qwen "$QWEN" "$RUN"
python "$scripts/live16.py" "$RUN" "$PREVIOUS" smol "$SMOL" "$RUN"
python "$scripts/explore16.py" "$RUN" "$RUN/Inspect.html"
~~~

`acquire16.py` measures a native response, the only possible alternate code direction and a norm-matched rotation. It saves the full set of probes even for prompts the live system would skip. Its offline memoization key includes every probe string and teacher-forced suffix. Identical keys never depend on the answer or another model output. The public API does no cross-request memoization. `live16.py` checks this equivalence and times independent calls. Place a file called `STOP` under `RUN` to stop acquisition at a record boundary. Stages refuse to overwrite completed observations.

`score16.py` counts originally valid decisions in the original lane. It separately evaluates the same policy after constraining malformed responses to one of the original codes. The external lane uses an explicit syntax override, which the default API leaves off. The prior method uses its checked valid-code policy. `ablate16.py` investigates what information helps the linear receiver. This secondary analysis was specified after the Qwen3 primary run. `Inspect.html` contains synthetic examples only.
