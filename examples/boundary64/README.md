# Check a policy change on a local decoder

[Python guide](../../docs/EVOLVE64.md) · [Evidence](../../docs/EVOLVE64_RESULTS.md)

## Start with dispatch tickets

Use Python 3.12, a new private directory and a dense local checkpoint. Run from the source root.

~~~sh
python -m pip install '.[apple]'  # or '.[hf]' for PyTorch
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=examples/boundary64
P=/path/to/new-private-folder
Q=/path/to/Qwen2.5-0.5B
L=/path/to/SmolLM2-360M
mkdir -p "$P/runs"
python "$S/tickets.py" "$Q" "$P/tickets.json" --backend mlx
~~~

For PyTorch use `--backend hf`. The tutorial simulates three policy revisions, asks about a new ticket, restores the private record and rolls back the last review. A model may decline an update. Inspect the number of changed cases, proposed scope, gain and false changes.

## Reproduce the 12-stream study on Apple silicon

Supply labeled local parquet files with original row and label order. Each input directory contains one `train*.parquet` and one `test*.parquet`. BANKING77 uses `text` and `label` starting with activate_my_card. CLINC150 uses `text` and `intent` starting with restaurant_reviews and nutrition_info. Data preparation records input hashes. The engine receives rendered questions and only the verdicts it requests. The research script implements an in-process simulated checker with the labels available to that checker. This is a procedural split, not process isolation.

~~~sh
set -e
python -m pip install pyarrow
python "$S/data.py" /path/to/banking /path/to/clinc "$P/data"
python "$S/run.py" "$P/data/learn.json" "$Q" "$P/runs/qwen.json"
python "$S/run.py" "$P/data/learn.json" "$L" "$P/runs/smol.json"
shasum -a 256 "$P"/runs/*.json > "$P/trained.sha"
shasum -a 256 -c "$P/trained.sha"
python "$S/score.py" "$P/data" "$P/runs" "$Q" "$L"
python "$S/recount.py" "$P/runs" > "$P/counts.json"
~~~

Use fresh paths. The scorer requires both completed records and replays each stream before scoring it. It evaluates the original format, revised wording, reordered fields and new aliases. The independent standard-library recount checks hashes, action eligibility, unique probes and all predicted reversals. To inspect a row, open `outputs.adaptive.predictions` in a private audit. Each of the four version arrays contains four consecutive groups of 64 answers in that format order. Label 0 means A. Do not publish private histories or source records.

The study uses internal hooks to share frozen features across controls. Use the public interface in [tickets.py](tickets.py) in applications.

## Separate word-order follow-up

~~~sh
mkdir "$P/direction-runs"
python "$S/data.py" /path/to/banking /path/to/clinc "$P/directional" --directional
python "$S/score.py" --directional "$P/directional" "$P/direction-runs" "$Q" "$L"
~~~

The follow-up locks each model's six fits before reading held-out decisions. It uses the stored readers in memory. Each counts file includes the matched tree, spelling control, original selector and its same-query variant. Here `adaptive` denotes `feature_order="mixed"`. In the primary study it denotes the initial `"short"` order. Use the identical two model revisions and label ordering for direct comparison.
