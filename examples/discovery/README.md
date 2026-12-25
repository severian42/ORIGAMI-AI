# Reproduce the discovery experiment

Read the [API guide](../../docs/DISCOVERY.md) and [results](../../docs/DISCOVERY_RESULTS.md). From the matching source checkout, `python examples/discovery/demo.py` exercises the selector without a model. `local.py` runs a tiny invoice comparison through the public trainer. Use the scripts below for the larger MLX study. They cache the frozen part of each network, keep every adapter checkpoint and evaluate control policies by replay. Never ship the study files.

## Inputs

Use an Apple Silicon Mac, MLX, PyArrow and full local snapshots of Qwen3-1.7B and SmolLM3-3B. Set `QWEN` and `SMOL` to those directories. Prepare `public` and `chains` using the [first section of the 3.4 reproduction guide](../mastery/README.md). No 3.4 model training is required. Set `MASTERY` to that working directory. Allow several additional GB of private storage.

Set `RAW` to a directory with `sst2-train.parquet` and `sst2-validation.parquet`, copied from `sst2/{train,validation}-00000-of-00001.parquet` in [GLUE](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2). The builder checks [pinned file digests](../../src/origami/benchmark/panel.py). Use the same files for verification. The scripts operate locally.

~~~sh
set -eu
python -m pip install ".[apple]" pyarrow
D="$PWD/examples/discovery"
umask 077
mkdir "$HOME/discovery-run"
cd "$HOME/discovery-run"
python "$D/catalog.py" "$MASTERY/chains" "$MASTERY/public" "$RAW" panels
python "$D/fit.py" "$QWEN" panels smoke-q3 --smoke
python "$D/fit.py" "$SMOL" panels smoke-s3 --smoke
~~~

The builder separates training/development, test prompts and test labels. It handles the labels, so use independent custodians for a truly blind trial. A smoke run checks the initial readout and one real training block for every recipe on both tasks for the first seed. Run one job at a time. Keep incomplete attempts separate. `fit.py` can skip already completed branches with identical setup, but partial branch directories must be set aside first.

## Run just the live selector

~~~sh
python "$D/live.py" "$QWEN" q3 panels live-example --task paths
~~~

The live run advances only the winning pilot after the decision. Per-block files include development logits, practice records, checkpoint arrays and IDs. The selector cannot read evaluation inputs or labels through this interface. It does not export a deployable adapter.

## Full factorial controls and withheld test

~~~sh
python "$D/fit.py" "$QWEN" panels q3
python "$D/fit.py" "$SMOL" panels s3
python "$D/lock.py" panels .
python "$D/lock.py" panels . --verify
python "$D/decode.py" "$QWEN" q3 panels .
python "$D/decode.py" "$SMOL" s3 panels .
python "$D/report.py" . > results.json
python "$D/verify.py" . --raw "$RAW"
for task in paths reviews
do
  python "$D/live.py" "$QWEN" q3 panels "live-q3-$task" --task "$task" --compare .
  python "$D/live.py" "$SMOL" s3 panels "live-s3-$task" --task "$task" --compare .
done
~~~

`lock.py` replays affordable prefixes and writes the choices and hashes once, before decoding. `decode.py` requires the lock, restores selected arrays, verifies development logits, compares cached and full passes on sample batches, and writes ungraded predictions. `report.py` requires all four prediction files before scoring. `verify.py` independently checks pilot scores, counts and raw review provenance. Last, `live.py --compare` requires the entire live receipt to equal its prefix replay. Hardware, software versions and numeric precision can change exact receipts across machines. Rerun an entire comparison if the implementation changes.

The optimized study uses fixed padding for training, a shared frozen prefix and direct label-column projection. The general public trainer runs full forwards, supports variable lengths and adds optional live protection. Its timings and rounding can differ. Do not reuse pilot labels for a final generalization claim.

## Optional response diagnostic

After fixing the primary results, examine an extreme preference for a particular answer slot. This is exploratory. It never feeds back into the training decision.

~~~sh
python "$D/format_probe.py" "$QWEN" . q3
python "$D/format_probe.py" "$SMOL" . s3
python "$D/readout.py" . > readout.json
~~~

The probe crosses two development prompt formats with two answer tokenizations on the frozen models. The second script compares ordinary, development-centered, paired and deliberately mismatched readings on the already saved review predictions. Keep this analysis separate from the one-answer-per-prompt result.
