# Route a travel case with two separately trained skills

A new request needs someone who understands both the problem and the travel service. Four handlers specialize in different combinations. Changing just the service or just the problem changes the correct handler.

~~~sh
python -m pip install '.[apple]'
D=$(mktemp -d)
python examples/latent70/demo.py /path/to/local/model --backend mlx --save "$D"
~~~

For PyTorch install `.[hf]` and use `--backend hf`. Use a dense local Qwen2.5-0.5B or SmolLM2-360M base snapshot. The demo fits two maps on disjoint sets of 16 same-meaning pairs. Each map sees just its own texts. The example scores all four combinations, removes both maps, reloads them in reverse order and repeats the decisions. A new model can abstain or guess incorrectly. A working reload is a different test from correct predictions.

[Developer guide](../../docs/EVOLVE70.md) · [Results and limitations](../../docs/EVOLVE70_RESULTS.md)

## Reproduce the language study

Use Python 3.12, Apple MLX and the [local BANKING77 and CLINC150 Parquet inputs](../memory67/README.md). Preserve the original class IDs, splits and row order. Use an empty working directory outside the repository. This generates private data and model records. Neither the model nor the datasets are distributed with the package.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=$(mktemp -d)
B=/path/to/banking
C=/path/to/clinc
Q=/path/to/Qwen2.5-0.5B
L=/path/to/SmolLM2-360M
S=examples/latent70
python examples/consolidate68/data.py "$B" "$C" "$D/old"
python examples/transport69/data.py "$B" "$C" "$D/old" "$D/prior"
python "$S/data.py" "$B" "$C" "$D/old" "$D/prior" "$D/panels"
python "$S/study.py" dev "$D/panels" "$D/dev" "$Q" "$L"
python "$S/recount.py" "$D/dev" > "$D/dev.json"
python "$S/study.py" test "$D/panels" "$D/held" "$Q" "$L"
python "$S/recount.py" "$D/held" > "$D/report.json"
~~~

The older scripts construct exclusion lists. The measured study requires MLX, the exact two model geometries and normal Python assertions. It limits its own MLX free cache to 256 MiB. Library calls leave your allocator settings alone. If calibration abstains, the research script stops rather than scoring a substitute. Check development before opening test outputs. Score changes are possible across backends and batching layouts.

`new_pair` tests combinations of familiar topics and `new_intent` tests categories absent from skill fitting. For each model and split, `arms.linked` contains the actual decoder results. `correct` is out of 768, `complete` is out of 192 and `both_names` is out of 384. `fixed` and `broken` count the internal route's wins and losses against each comparator. Inspect `direct_linked` for the same maps without the second model pass and `direct_full` for uncompressed features. Recount checks the saved score geometry and both erasures using NumPy alone. It cannot attest to file origin.
