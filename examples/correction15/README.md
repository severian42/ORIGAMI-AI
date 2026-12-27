# Correct one answer with MLX

Use the local source alpha on Apple Silicon with a dense, tied SmolLM3-3B or Qwen3-1.7B checkpoint. No model, dataset or policy is bundled. Create a private output directory. The quick version uses four teaching and three development events to check calibration, reloading and inference. Use `--full` for all 48 and 24 events. It is normal for a policy to decide to leave everything alone.

~~~sh
python -m pip install '.[apple]'
mkdir -p "$PRIVATE"
python examples/correction15/demo.py "$MODEL" "$PRIVATE/control.json"
~~~

[What changes inside the model](../../docs/CORRECTION.md) · [Python signatures](../../docs/SYMBOLS.md#receivercorrector-methods)

## Reproduce the research comparison

This second workflow is optional and makes thousands of model calls. Use fresh directories. To run the same controls, complete the [1.4 comparison](../disentangle14/README.md) first. Set `PREVIOUS` to its run directory including both CE seeds per model and `audit/qwen/panel.json`. Set `WINO` to a local WinoGrande validation parquet with sentence, option1, option2 and answer columns. Install `pyarrow` for parquet. Set `QWEN` and `SMOL` to local model directories. Use private absolute paths. Keep the two calibration and challenge stages separate. The evaluation stores raw text, first-token scores, decoded token IDs, policy decisions and feature vectors.

~~~sh
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts=examples/correction15
mkdir "$RUN"
mkdir "$RUN/calibrate"
for job in qwen-829-ce smol-829-ce qwen-1553-ce smol-1553-ce; do
  case "$job" in qwen*) model=$QWEN ;; smol*) model=$SMOL ;; esac
  python "$scripts/acquire.py" "$RUN/calibrate" "$model" "$PREVIOUS/$job"
done
python "$scripts/select15.py" "$RUN/calibrate" lock > "$RUN/selection.log"
shasum -a 256 "$RUN"/calibrate/*/*.json "$scripts"/*.py "$WINO" > "$RUN/lock"
for job in qwen-829-ce smol-829-ce smol-1553-ce qwen-1553-ce qwen-base smol-base; do
  case "$job" in qwen*) model=$QWEN ;; smol*) model=$SMOL ;; esac
  python "$scripts/trial15.py" "$RUN" "$PREVIOUS" "$WINO" "$job" "$model"
done
shasum -a 256 -c "$RUN/lock"
python "$scripts/recount15.py" "$RUN"
python "$scripts/stock15.py" "$RUN" qwen "$QWEN"
python "$scripts/stock15.py" "$RUN" smol "$SMOL"
python "$scripts/recount15.py" "$RUN" --stock
python "$scripts/view15.py" "$RUN" "$RUN/inspect.html"
~~~

`acquire.py` deliberately uses the previously saved research adapters, including ones that did not qualify for release. Its `pilot-only.json` checks serialization and cannot serve. Only the selected `control.json` has thresholds. `stock15.py` repeats calibration on the original model and checks its unedited output against `trial15.py`. `recount15.py` rebuilds the decisions, verifies the records and computes paired intervals on CPU. `view15.py` shows the synthetic challenge without including the external dataset. Repeated sentences, mappings and seeds do not constitute independent language tasks.

Place a file called `STOP` in the run directory to halt the next monitored evaluation step. The short demo and stock calibration have their own timeout. To resume a failed job, archive its incomplete directory and logs first. Keep audit data, local model weights and policies outside the source tree.
