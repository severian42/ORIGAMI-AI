# Transformation-Invariant Active Learning

[Developer walkthrough](../../docs/INVARIANT113.md) · [Results](../../docs/INVARIANT113_RESULTS.md) · [Study plan](PLAN.md) · [Historical tuning](DEVELOPMENT.md) · [Fixed comparisons](METHODS.md) · [Influence analysis](ATTRIBUTION.md)

Run `python examples/invariant113/demo.py` from the development checkout with the package installed. Run `python examples/invariant113/recount.py` to display the published aggregates. Recalculating them from individual predictions requires the private run or a local replication.

## Recreate the study

Use the [11.0 first path and extra](../nexus11/README.md) as ROOT, the [11.1 fresh](../isolation111/README.md) directory as PREVIOUS, and [11.2 with its diagnostic capture](../active112/README.md) as ACTIVE. CLINC points at a local copy of CLINC150 data_full.json. INKLING and QWEN are local checkpoints matching those earlier studies. Use Python 3.12, NumPy 2.5.5 and the same MLX and model environment. Set STUDY to an unused private directory outside the checkout. Use one checkpoint at a time. Observe the memory limits in the capture script. Install from this checkout with the apple extra.

~~~bash
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$STUDY"
app=examples/invariant113
python "$app/panels.py" "$ROOT" "$PREVIOUS" "$ACTIVE" "$CLINC" "$STUDY/fresh"
python "$app/develop.py" "$ROOT" "$ACTIVE" "$STUDY/tune.json"
python examples/nexus11/capture.py "$INKLING" "$STUDY/fresh" "$STUDY/fresh/inkling"
python examples/nexus11/capture.py "$QWEN" "$STUDY/fresh" "$STUDY/fresh/qwen"
python "$app/train.py" "$ROOT" "$STUDY/fresh" "$STUDY/policies"
python "$app/evaluate.py" "$ROOT" "$STUDY/fresh" "$STUDY/policies" "$STUDY/results"
python "$app/verify.py" "$ROOT" "$STUDY/fresh" "$STUDY/policies" "$STUDY/results" "$STUDY/verify.json"
python "$app/recount.py" "$STUDY" "$STUDY/counts.json"
python "$app/influence.py" "$ROOT" "$STUDY"
~~~

The historical development script checks the frozen choice. It never sets a parameter from fresh outcomes. Capture uses a prompt-only bank in hash order and checkpoints progress. Training constructs the previous receiver from development evidence. Its review service owns the support answer file. Each policy can query only the selected verdicts through its callback. Both fits and both journals must be pinned before evaluation reads the test files. This is procedural separation on a trusted machine. For an adversarial evaluation give a separate custodian control of the private labels.

Evaluation records margins, full query paths, rephrasing diagnostics, costs and the independent export decision. Verification reconstructs the first-order optimality equations without the production solver and recounts the primary outcome by pair identity. Recounting resamples entire skill families. The influence audit holds seven labels and all available geometry fixed. Keep model features, records, queries and candidate receivers private.
