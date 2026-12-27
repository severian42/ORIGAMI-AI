# Teach a controller what to inspect after a failure

[Guide and contracts](../../docs/EVOLVE80.md) · [Results and limits](../../docs/EVOLVE80_RESULTS.md)

## Try it first without a model

Run from the extracted source distribution or checkout. The example needs only the base package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/diagnosis80/demo.py
```

The tiny historical dataset teaches an interaction. Receipt and carrier status each look useless alone. The controller reads both and suggests a pickup. This is a fixture with no real actions. To try your own task, replace the table with actual sandbox measurements and wire the callbacks to isolated, independently checked actions.

## Reproduce the larger lab

These are research scripts. The joint benchmark needs both model snapshots, two Python environments, local BANKING77 parquet files and several GB of scratch space. No weights or datasets ship here. Use Python 3.12 and a private directory. The scope fixture can run on either backend. The full script below runs both backends sequentially on Apple Silicon. The examples use internal measurement functions pinned to this release. Use the public policy API for applications.

```bash
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Set QWEN, SMOL and PARQUET to absolute local directories first.
: "${QWEN:?Qwen2.5-0.5B base}" "${SMOL:?SmolLM2-360M base}" "${PARQUET:?BANKING77 train and test directory}"
D=examples/diagnosis80
C=examples/credit79
O=$(mktemp -d)
H="$O/history"
echo "$O"
python -m venv "$O/apple"
python -m venv "$O/torch"
M="$O/apple/bin/python"
F="$O/torch/bin/python"
"$M" -m pip install '.[apple,demo]'
"$F" -m pip install '.[evolve,demo]' scikit-learn scipy pyarrow
mkdir -p "$H/controllers"
"$F" "$C/panel.py" "$H/panel"
"$F" "$D/panel.py" "$O/panel"
"$F" "$D/banking.py" prepare "$PARQUET" "$O/bank"

for model in qwen smol; do
  snapshot="$QWEN"
  if [ "$model" = smol ]; then snapshot="$SMOL"; fi
  "$M" "$D/banking.py" measure "$snapshot" mlx "$O/bank" "$O/features-$model"
  for be in mlx hf; do
    py="$M"
    if [ "$be" = hf ]; then py="$F"; fi
    name="$be-$model"
    parent="$H/controllers/$name"
    "$py" "$C/fit.py" "$snapshot" "$be" "$parent"
    "$py" "$C/native.py" "$snapshot" "$be" "$parent" "$H/panel"
    "$py" "$D/native.py" "$snapshot" "$be" "$parent" "$O/panel" "$O/$name"
  done
done

"$F" "$D/evaluate.py" scores "$O"
"$F" "$D/evaluate.py" freeze "$O" "$H" "$O/frozen"
"$F" "$D/report.py" "$O" "$O/frozen" "$O/results.json"

for model in qwen smol; do
  snapshot="$QWEN"
  if [ "$model" = smol ]; then snapshot="$SMOL"; fi
  for be in mlx hf; do
    py="$M"
    if [ "$be" = hf ]; then py="$F"; fi
    name="$be-$model"
    "$py" "$D/live.py" "$snapshot" "$be" "$O" "$H/controllers/$name" "$name" "$O/live-$name.json"
  done
done
```

The recorded run reused 7.9 history. To reuse an existing archive, point `H` at a directory with `panel` and `controllers/{mlx,hf}-{qwen,smol}` and omit the three history-generation commands. New fits can vary by backend. Use a fresh output directory, record your versions and hash inputs. On a single backend you can run one scope study without BANKING77. Generate that backend's historical folder, panel and native file using the commands above. Then from this example directory run the following Python code with `root`, `history` as paths.

```python
from evaluate import select, save, sha
from report import score
out = root / "frozen"
out.mkdir()
tag = "mlx-qwen"
select(root, history, out, tag)
save(out / "lock.json", {tag: sha(out / tag / "freeze.json")})
print(score(root, out, tag))
```

## How to read the artifacts

- `native.json` contains a factored offline table of paired readings and selector outputs. `features-*/` holds the two full labeled-by-position feature views and classifier scores. Protect these as sensitive.
- `frozen/<tag>/freeze.json` records the candidate grid, schemas, chosen policies and file hashes. `predictions.npz` records hypothetical proposals on **every** row for the unsafe-use control. The three columns in each `pred_*` array are the zero-based repair index (−1 for none) and two one-based probe IDs (0 for unused).
- `report.py` checks the frozen artifacts before grading. `results.json` counts attempted fixes on confirmed failures, including rejected trials. The lock detects accidental changes with a trusted copy. It cannot prevent a person with write access from changing the study.
- `live.py` reopens the models and calls the policy with on-demand probes. It compares the result against replay only after each request and repeats old readings around the run. An exception aborts verification.
- To repeat the exploratory matched control, within each model partition confirmed failures by the initial context in `predictions.npz`. Permute the selected paths together with their terminal action within each partition. For each destination score its **own** candidate at the reassigned action, keeping deferrals. Use NumPy default_rng(8071), 2,000 repetitions, sorted contexts. This preserves action and slot counts. The main shuffled arm instead permutes the observations before planning.
