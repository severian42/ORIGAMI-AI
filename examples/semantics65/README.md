# Test whether a relationship survived a rewrite

[API](../../docs/EVOLVE65.md) · [Results and limitations](../../docs/EVOLVE65_RESULTS.md)

## A five-minute example

Use Python 3.12 and a local dense decoder. Install from the source root. The demo fits a small fixture and prints the scope and direction of three held-out judgments.

~~~sh
python -m pip install '.[apple]'  # or '.[hf]' for CPU PyTorch
export HF_HUB_OFFLINE=1
python examples/semantics65/demo.py /path/to/Qwen2.5-0.5B --backend mlx
~~~

For PyTorch choose `--backend hf`. The demo is a smoke test. It is too small for real calibration. The labels refer to the relationship as expressed by the fixture. They require independent review for your domain.

## Full matched study

Use Apple silicon and local Qwen2.5-0.5B and SmolLM2-360M checkpoints, revisions starting with `060db6499f32` and `f8027fd0eaee`. Supply a local copy of the English PAWS labeled final validation parquet with `sentence1`, `sentence2`, `id` and `label`. The original source digest was `7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d`. No text from that dataset ships here.

~~~sh
set -e
umask 077
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/path/to/new-private-study
Q=/path/to/Qwen2.5-0.5B
S=/path/to/SmolLM2-360M
E=examples/semantics65
mkdir -p "$P/runs"
python "$E/data.py" /path/to/paws-validation.parquet "$P/data"
python "$E/study.py" fit "$P/data" "$P/runs" "$Q" "$S"
shasum -a 256 "$P"/runs/*fit.json > "$P/fit.sha"
shasum -a 256 -c "$P/fit.sha"
python "$E/study.py" audit "$P/data" "$P/runs" "$Q" "$S"
python "$E/recount.py" "$P/data" "$P/runs" > "$P/summary.json"
~~~

Both fitted contracts must exist before scoring. Each replay compares hashes of inputs and coefficients plus the selected settings. Small numerical changes from a different stack may require recreating the fit in a new directory. Private files contain raw examples, margins and decisions. The study uses internal measurement hooks to share the exact same hidden states. Use the public `SemanticEquivalence` API in applications. Packed inference corresponds to `predict(cases, isolated=False)`.

## Follow-up tests

~~~sh
python "$E/followup.py" "$P/data" "$P/fresh"
python "$E/followup.py" "$P/data" "$P/fresh" "$Q" "$S"
python "$E/values.py" "$P/fresh" "$Q" "$S"
~~~

Keep `fresh` next to `runs`. The first command generates the alternative teaching set and new challenge. The second checks the original fit and compares the two lessons with the same review counts. The third tests a separate assumption that someone already extracted two possible values in each vocabulary. It checks an assignment identity and saves the component scores. See `report.counts` in the stress records and `report.fresh.records` in the value files.
