# Reproduce Evolve 6.6 locally

[How it works](../../docs/EVOLVE66.md) · [Results and limitations](../../docs/EVOLVE66_RESULTS.md)

From the source root, use an isolated Python 3.12 environment. The demo uses two built-in cases, a small inventory record and a disposable in-memory SQLite database. It never runs model output.

~~~sh
python -m pip install '.[apple]'  # or '.[hf]'
python examples/consequence66/demo.py /path/to/local/model --backend mlx
# For PyTorch use --backend hf
~~~

## Full study on Apple Silicon

Use local Qwen2.5-0.5B and SmolLM2-360M base snapshots, plus a local copy of [COPA](https://commonsensereasoning.org/2011/papers/Roemmele.pdf) in SuperGLUE parquet format. Name the files copa-train.parquet and copa-validation.parquet. Required columns are premise, question, choice1, choice2, idx and the zero-based label. Keep all generated files in a **new private directory outside the checkout**. PyArrow is needed only for conversion. You can run conversion separately, with the library installed in that environment as well.

~~~sh
python -m pip install pyarrow
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
Q=/path/to/qwen
S=/path/to/smollm
D=$(mktemp -d)
E=examples/consequence66
mkdir "$D/copa"
python "$E/data.py" /path/to/parquet "$D/copa"
python "$E/study.py" fit "$D/copa" "$D/runs" "$Q" "$S"
python "$E/study.py" test "$D/copa" "$D/runs" "$Q" "$S"
python "$E/stress.py" "$D/copa" "$D/runs" "$Q" "$S"
python "$E/ledger.py" "$D/copa" "$D/runs" "$Q" "$S"
python "$E/recount.py" "$D/runs"
~~~

The study uses 202 training and 48 validation effect items. Study scripts share one measurement per panel across ranking methods. The primary policy is adaptive. Development selection uses the most hits in two checks, then in one, then fixed list order. Budget is two of four, except for catalog search with ten ordered checks. Only fit sees the training labels. An external judge must provide outcomes in a deployment.

The optional second argument to recount is a previous 6.5 study directory with data/transfer.json and runs/{qwen,smol}-audit.json. It joins exact statement records to compute how many old errors a checked difference would veto. Without those records the rest of the report still works. Recount checks raw score arithmetic, feedback, paired families, SQL truth and ledger balances without calling a model. It cannot prove the author's log conventions or the trustworthiness of the files.

Reference snapshots are Qwen 060db6499f32faf8b98477b0a26969ef7d8b9987 and SmolLM f8027fd0eaeea54caa13c31d31b9fdc459c38b49. Exact numerical replay can be sensitive to device, backend, software versions and batching. No dataset or model ships in this example.

For the exploratory boundary reuse audit run `python "$E/boundaries.py" "$D/runs"` after the test phase. It reconstructs two SQLite services, captures prior boundaries using the first alone, and checks the learned and fixed axis orders against exhaustive results. It also substitutes the first service for the second to check which original observations could have come from identical services. This additional setup is outside the original budget.
