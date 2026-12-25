# Receiver Synthesis · offline reproduction

Read the [user guide](../../docs/SYNTHESIS37.md) and [findings](../../docs/SYNTHESIS37_RESULTS.md). The API and backend reads are in the wheel. The example files are in the source distribution and checkout.

## Support tickets

With a supported local checkpoint, choose one of the following. The example exercises 192 synthetic requests. It uses an independent prompt for each direction, and only the independently screened readout or its fallback answers new tickets. Inspect `decision` if a candidate is rejected.

~~~sh
python examples/synthesis37/local.py "$MODEL" --backend mlx
python examples/synthesis37/local.py "$MODEL" --backend hf --device cpu
~~~

## Reproduce both panels

Use Python 3.12, NumPy, PyArrow, the Apple extra and local Qwen3-1.7B and SmolLM3-3B checkpoints on a suitable Apple Silicon machine. Set `QWEN` and `SMOL` to the model directories. Set `RAW` to the six digest-checked Parquet files listed in the [3.6 guide](../receiver36/README.md#data-and-full-training). Use the same model revisions as [3.6](../../docs/RECEIVER36_RESULTS.md#inputs-and-scoring). No prior training run is needed. Run from the matching repository root. Use a new private output directory for every study. Logs, prompts, activation arrays and answers belong outside the repository.

~~~sh
set -eu
umask 077
python -m pip install ".[apple]" pyarrow
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D="$PWD/examples/synthesis37"
mkdir "$HOME/synthesis-study"
cd "$HOME/synthesis-study"
python "$D/data37.py" "$RAW" cases
python "$D/capture37.py" cases "$QWEN" smoke-q3 --smoke
python "$D/capture37.py" cases "$SMOL" smoke-s3 --smoke
python "$D/capture37.py" cases "$QWEN" q3
python "$D/capture37.py" cases "$SMOL" s3
python "$D/lock37.py" . locked
python "$D/lock37.py" . locked --verify
python "$D/report37.py" . locked gates.json
python "$D/report37.py" . locked gates.json --audit result.json
python "$D/verify37.py" . locked gates.json result.json --raw "$RAW"
~~~

The first study revealed both a failure to preserve correct decisions and a strong lexical control. The following separate experiment tests selective changes, adding mean input embeddings and an inverse-constrained difference. It uses the same fitting examples with entirely new confirmation, protection and final examples. This is a follow-up on familiar domains.

~~~sh
python "$D/fresh37.py" cases "$RAW" second/cases
cd second
python "$D/capture37.py" cases "$QWEN" q3
python "$D/capture37.py" cases "$SMOL" s3
python "$D/follow37.py" . locked
python "$D/lock37.py" . locked --verify
python "$D/report37.py" . locked gates.json
python "$D/report37.py" . locked gates.json --audit result.json
python "$D/verify37.py" . locked gates.json result.json --raw "$RAW"
~~~

- `capture37.py` records answer logits, pooled embeddings, final contextual averages and last-token states. The first batch of each panel chunk is checked against the ordinary model forward. Capture reads no truth files.
- `lock37.py` and `follow37.py` read teaching and development labels only. They save candidate predictions for all later panels, controller recipes and a digest manifest. Keep a separately trusted copy of the digest. Changed hardware or software may produce different floating-point results.
- `report37.py` first applies the independent gates. The separate `--audit` command verifies those choices before using the last answer key. Inspect `cells`, `effects` and `summary`. `existing` is the development-selected frozen incumbent. `proposal` is what the candidate would have done. `gated` is what the controller chose. Comparisons to every existing method exclude fine-tuned weights.
- `verify37.py` recounts decisions in scalar Python from stored predictions. With `--raw` it checks original source labels and rendered text. It recomputes path answers from the moves. It cannot certify the origin of hidden measurements or prevent someone with access to the keys from tuning on them. No scripts deploy adapters or upload data.

## Inspection after the follow-up

From inside the second directory, with the same environment, these commands print aggregates, run the post-hoc word-count and mirrored-example controls, and replay the two accepted route decisions with the public API. The live check repeats model inference. It expects the same checkpoints and the original numerical environment.

~~~sh
python "$D/tables37.py" .
python "$D/attribution37.py" . locked attribution.json
python "$D/live37.py" . "$QWEN" q3
python "$D/live37.py" . "$SMOL" s3
~~~
