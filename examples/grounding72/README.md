# Review a local model's shipping decisions

A customer asks for pickup. The order arrives at their home. Did the service match the request? This example fits three small maps and a relational operator, checks a proposed correction against verified fixtures, prints the decision paths, exercises the protected route and rolls back. It runs on synthetic descriptions without a dataset download. Tiny calibration sets often leave the gate disabled. An abstention or rejected proposal is a valid outcome.

From this checkout choose one installation and a compatible local model directory. Both the [previous shipping lesson](../operators71/demo.py) and this directory must be present.

~~~sh
python -m pip install '.[apple]'
python examples/grounding72/demo.py /path/to/model --backend mlx
~~~

~~~sh
python -m pip install '.[hf]'
python examples/grounding72/demo.py /path/to/model --backend hf
~~~

[How the controller works](../../docs/EVOLVE72.md) · [Results and limits](../../docs/EVOLVE72_RESULTS.md)

## Reproduce the experiments privately

Use Python 3.12. Start from [the 7.1 instructions](../operators71/README.md), through creation of `$D/panels`. Keep the earlier exclusion lists, input versions and shell variables. `$A` and `$H` are separate Apple and PyTorch Python environments. `$P` has PyArrow. Use the original Qwen2.5-0.5B and SmolLM2-360M local snapshots. The study scripts need NumPy and safetensors. This workflow creates new data directories and fails if they already exist. Never distribute private panels, outputs or learned weights without permission.

~~~sh
set -eu
umask 077
E=examples/grounding72
X="$D/study72"
mkdir -p "$X/sources"
cp -R "$D/panels" "$X/sources/panel71"
"$P" "$E/data.py" "$B" "$C" "$D/old" "$D/prior" "$D/last" "$D/panels" "$X/panels"
"$P" "$E/witness_data.py" "$B" "$C" "$D/old" "$D/prior" "$D/last" "$D/panels" "$X/panels" "$X/extra"
"$P" "$E/transfer_data.py" "$B" "$C" "$D/old" "$D/prior" "$D/last" "$X"
for backend in mlx hf; do
  if [ "$backend" = mlx ]; then run="$A"; else run="$H"; fi
  "$run" "$E/inherit.py" "$X" "$backend" "$Q" "$S"
  "$run" "$E/capture.py" "$X/panels" "$X/capture" "$backend" "$Q" "$S"
  for step in dev test; do
    "$run" "$E/study.py" "$step" "$X/sources/panel71" "$X/panels" "$X/capture/$backend" "$X/sources/$backend" "$X/$backend"
  done
  "$run" "$E/route.py" "$X/$backend" "$backend" "$Q" "$S"
  "$run" "$E/recount.py" "$X/sources/panel71" "$X/$backend" > "$X/score-$backend.json"
  "$run" "$E/faults.py" "$X/sources/panel71" "$X/capture/$backend" "$X/sources/$backend" > "$X/fault-$backend.json"
  "$run" "$E/extra.py" "$X" "$backend" "$Q" "$S"
  "$run" "$E/corroborate.py" "$X" "$backend" > "$X/witness-$backend.json"
  "$run" "$E/transfer.py" "$X/transfer" "$backend" "$Q" "$S"
  "$run" "$E/transfer_score.py" "$X/transfer" "$backend" > "$X/transfer-$backend.json"
done
~~~

`inherit.py` rebuilds earlier teaching assets with the frozen 7.1 options. The original runs reused the archived files. To check historical output drift, pass an optional final directory containing 7.1's `qwen/native` and `smol/native` to `recount.py`. Scores for newly fitted operators use separate concept books. `corroborate.py` reproduces the exploratory answer agreement rule. `transfer.py` and `transfer_score.py` test the stricter rule in the library. Use the [demo](demo.py) for the supported API. The study scripts use internal functions for batched instrumentation.
