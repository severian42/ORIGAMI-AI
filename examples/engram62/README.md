# Dynamic Relational Engram · local replay

[Python guide](../../docs/EVOLVE62.md) · [Result and decision criteria](../../docs/EVOLVE62_RESULTS.md)

Run the small ticket example before the longitudinal study. It only needs a local checkpoint. The comparison harness uses MLX and private per-request logs. Run on an idle Apple silicon machine with Python 3.12. Keep the output directory outside Git.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
ROOT=/path/to/fresh/private-folder
QWEN=/path/to/Qwen2.5-0.5B
SMOL=/path/to/SmolLM2-360M
S=examples/engram62
mkdir -p "$ROOT/runs"
python "$S/tickets.py" "$QWEN" "$ROOT/tickets.json" --backend mlx
~~~

## Prepare data

Supply a directory with one train and one test parquet for BANKING77 (original integer IDs and text), a HotpotQA validation parquet with question and type, and a local labeled sentiment JSON. Keep the original data order. The last input is a dictionary with keys `seed`, `practice`, `cal`, `test`. Each contains rows `[id, text, label]` with negative 0 and positive 1. Teaching and development come from the first three lists. Only test supplies external examples. The original run reused a local SST-2 subset. Its rows are excluded from this package.

To create a **new** slice from local GLUE SST-2 train and labeled validation parquets, use the following example. Replacing a data input changes the panel. Preserve input digests and record which data you used.

~~~python
import json
from pathlib import Path
import pyarrow.parquet as pq

def read(filename):
    rows = pq.read_table(filename, columns=["sentence", "label"]).to_pylist()
    return [[i, row["sentence"], row["label"]] for i, row in enumerate(rows[:1000])]

with Path("sst.json").open("x") as out:
    json.dump(dict(seed=[], practice=read("train.parquet"), cal=[],
                   test=read("validation.parquet")), out)
~~~

~~~sh
set -e
python "$S/data.py" /path/to/banking /path/to/hotpot.parquet /path/to/sst.json "$ROOT/data"
for seed in 621 827; do
  python "$S/study.py" "$QWEN" "$ROOT/data" "$ROOT/runs/qwen-$seed" --seed "$seed"
  python "$S/study.py" "$SMOL" "$ROOT/data" "$ROOT/runs/smol-$seed" --seed "$seed"
done
for seed in 621 827; do
  python "$S/score.py" "$ROOT/runs" "$ROOT/data" --cell "qwen-$seed" --model "$QWEN"
  python "$S/score.py" "$ROOT/runs" "$ROOT/data" --cell "smol-$seed" --model "$SMOL"
done
python "$S/score.py" "$ROOT/runs" "$ROOT/data" > "$ROOT/summary.json"
~~~

The learning process only reads `lessons.json`. The audit checks all four ledgers and checkpoint digests before opening `sealed.json`. Keep these files private. Separation is procedural, not a secure enclave. Use the same environment and model files for replay. A new run on another machine can complete a different number of checkpoints under the five-second ceiling. If an arm misses every checkpoint, treat the run as incomplete.

`table.all` counts both members of each pair for `immediate` and `final`. `final_correct` counts individual answers. `lost_ever` tracks any later miss among initially correct old answers. `forced` bypasses the promotion gate to isolate the mechanism on first encounter. `passes` uses the joint acquisition, superiority and preservation criterion. Shared model load, audit and per-method work are separate fields.

## Secondary timing sensitivity

The original study also ran a shorter schedule for the gradient arms to approximate the observed total wall time of Dynamic including 40 new queries per lesson. Run it after the primary analysis with an empty destination. This script fits all four cells before opening the external split. It retains the primary receiver and two learning rates and uses the fixed steps reported in the [results](../../docs/EVOLVE62_RESULTS.md). Different hardware can give a different time match.

~~~sh
python "$S/budget.py" "$QWEN" "$SMOL" "$ROOT/data" "$ROOT/short"
~~~
