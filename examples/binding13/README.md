# NEXUS 1.3 · Who sent the parcel?

Install the local alpha from the root of the source tree with `python -m pip install '.[apple]'` on Apple Silicon. Give the demo a **local**, dense, tied SmolLM3-3B or Qwen3-1.7B checkpoint directory and a fresh private folder.

```sh
python examples/binding13/demo.py "$MODEL" "$PRIVATE/demo" --steps 32
```

The first comparison counts complete events and checks unrelated copy prompts. The last table inspects the candidate even if the screen failed. `reverse` is a causal test, not a way to answer a single prompt. The script keeps the underlying checkpoint unchanged. Read [the developer guide](../../docs/BINDING.md) before reusing the procedure.

## Repeat the full comparison

This is optional and much more expensive. Use a fresh absolute `RUN` directory, a local copy of SQuAD 2.0 `dev-v2.0.json` at `SQUAD` and a `DATA` directory containing `ARC-Easy-validation.parquet`, `ARC-Challenge-validation.parquet` and `copa-validation.parquet` as in the NEXUS validation fixture. Also install `pyarrow`. Keep the original source layouts. The scripts use no network and save prompts, generated answers, local adapter weights and internal vectors. Keep that directory private.

```sh
set -eu
mkdir -p "$RUN/dev"
scripts=examples/binding13
python "$scripts/rates.py" "$QWEN" "$RUN/dev/qwen.json"
python "$scripts/rates.py" "$SMOL" "$RUN/dev/smol.json"
python "$scripts/fit_study.py" "$RUN" qwen "$QWEN"
python "$scripts/fit_study.py" "$RUN" smol "$SMOL"
python "$scripts/fit_study.py" "$RUN" > "$RUN/history.lock"
python "$scripts/challenge.py" "$RUN" qwen "$QWEN" "$DATA" "$SQUAD"
python "$scripts/challenge.py" "$RUN" smol "$SMOL" "$DATA" "$SQUAD"
python "$scripts/recount.py" "$RUN"
python "$scripts/explore.py" "$RUN"
# Optional exploratory readout, after the main decisions are locked
python "$scripts/choice_audit.py" "$RUN" qwen "$QWEN"
python "$scripts/choice_audit.py" "$RUN" smol "$SMOL"
```

Each training job runs 256 optimizer updates after calibration. There are six methods, two seeds and two models. Budget additional time for the rate search, the original models and live, repeated causal forwards. The two models run sequentially. Stop on `STOP` at the run root. Completed paths can be verified and skipped. Move interrupted partial paths to a private quarantine before restarting. Use disk space for 24 research adapters and audit records. No candidate is promoted by these scripts.

The primary metric is the share of 56 unseen transfer events with all eight answers correct, using fresh letters and unfamiliar templates. Report 28 paired identity clusters and template sensitivity separately. Source questions from SQuAD are repackaged with two supplied answer options to test role assignment. Those scores do not measure the official extraction task. The benchmark dataset files are not included.

Open `Binding.html` in that private folder for a local, interactive comparison of all eight answers and activation edits. No network connection is needed.
