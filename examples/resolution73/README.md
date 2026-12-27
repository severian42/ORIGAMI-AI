# One message, two customers

[API and math](../../docs/EVOLVE73.md) · [Experiment and limits](../../docs/EVOLVE73_RESULTS.md)

A customer says “Please do it the usual way for my account.” Two accounts have different histories. A local archive can answer binary questions about a control shipment, without supplying any rewording or looking up the answer to the current order. This synthetic example uses an explicit acceptance fixture and a versioned ledger per account. It runs on your local model. No dataset download is required.

From this checkout choose one backend. Keep the adjacent `operators71` example available.

~~~sh
python -m pip install '.[apple]'
python examples/resolution73/demo.py /path/to/model --backend mlx
~~~

~~~sh
python -m pip install '.[hf]'
python examples/resolution73/demo.py /path/to/model --backend hf
~~~

[demo.py](demo.py) fits the maps, opens a fresh scope per account, asks at most one question, saves and revalidates the facts, and changes the shipment with zero new observations. Compare `original`, `proposal` and `answer`. The models can choose different questions. If an answer or observation fails independent review it cannot become memory.

## Reproduce the private study

Use the [7.2 setup](../grounding72/README.md) for model snapshots, PyArrow, offline settings and exclusion lists. This study needs the earlier text fixtures through `transfer_data.py`. It does not require the previous model runs. Keep `$X` as the 7.2 work area, `$D` its parent, `$B` the BANKING77 directory, `$C` the CLINC150 directory, `$P` Python with PyArrow, `$A` the MLX environment and `$H` the PyTorch environment with safetensors. `$Q` and `$S` point to local Qwen2.5-0.5B and SmolLM2-360M snapshots. Install this checkout into both model environments. All paths below are private. Do not commit generated data, weights or traces.

~~~sh
set -eu
umask 077
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
E=examples/resolution73
Z=$(mktemp -d)
"$P" "$E/data.py" "$B" "$C" "$D/old" "$D/prior" "$D/last" "$X" "$Z/data"
for be in mlx hf; do
  if [ "$be" = mlx ]; then run="$A"; else run="$H"; fi
  "$run" "$E/train.py" "$Z" "$be" "$Q" "$S"
  "$run" "$E/study.py" "$Z" "$be" dev
  "$run" "$E/study.py" "$Z" "$be" locked
  "$run" "$E/native.py" "$Z" "$be" "$Q" "$S"
  "$run" "$E/recount.py" "$Z" "$be" > "$Z/score-$be.json"
  "$run" "$E/budget.py" "$Z" "$be" > "$Z/budget-$be.json"
  "$run" "$E/reuse.py" "$Z" "$be" "$Q" "$S"
  "$run" "$E/reuse_score.py" "$Z" "$be" > "$Z/reuse-$be.json"
done
~~~

`study.py` receives raw texts plus a binary response service backed by verified membership and the historical response table. Its development printout uses the development key. The locked strategy does not read test answer files. `native.py` decodes all seven candidate routes before scoring. `recount.py` scores every decision and reports what an ideal, separately charged checker would allow. `budget.py` replays independent decisions under smaller caps. `reuse.py` simulates approval on diagonal cases only. The remaining cells never teach memory. Internal functions in these scripts serve batched instrumentation. Use the public API in the [demo](demo.py) for applications.
