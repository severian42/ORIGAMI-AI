# Teach eight binary skills with one small adapter

[API and mechanism](../../docs/EVOLVE68.md) · [Study report](../../docs/EVOLVE68_RESULTS.md)

### Five-minute local example

~~~sh
python -m pip install '.[apple]'
D=$(mktemp -d)
python examples/consolidate68/demo.py /path/to/local/model --backend mlx --save "$D/receiver.safetensors"
~~~

For Hugging Face use the `hf` extra and `--backend hf`. The script builds a synthetic ticket-routing problem. It checks outcome verification, individual regressions, the original receiver after rollback and reopening a saved adapter. It keeps the original model if training stalls.

### Reproduce the controlled comparison

Use Python 3.12 and a checkout containing both this directory and [memory67](../memory67/README.md). Use local BANKING77 and CLINC150 Parquet inputs and the same model snapshots described in that guide. Keep dataset order, original class IDs and tokenizer files. The scripts will create private prompt files and model score logs. Keep them outside the repository.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=examples/consolidate68
Q=/path/to/Qwen2.5-0.5B
L=/path/to/SmolLM2-360M
D=$(mktemp -d)
python "$S/data.py" /path/to/banking /path/to/clinc "$D/panels"
python "$S/study.py" dev "$D/panels" "$D/results" "$Q" "$L"
python "$S/study.py" test "$D/panels" "$D/results" "$Q" "$L"
python "$S/study.py" legacy "$D/panels" "$D/results" "$Q" "$L"
python "$S/controls.py" "$D/panels" "$D/results" "$Q" "$L"
python "$S/recount.py" "$D/panels" "$D/results" > "$D/report.json"
~~~

Run normally with assertions enabled. Keep development separate from evaluation. Use an empty destination and a quiet GPU. Input verification, previous observations, solver work and unsuccessful trials all count toward fit time. Execution time will vary with hardware, precision and prompt packing.

- `data.py` reserves previous intent classes, creates 64 held-out binary lessons in eight groups and recreates the historical domain switch. Tests reuse each course in opposite orders.
- `study.py` first selects regularization on two development courses. The main comparison reads the frozen choices. Primary, fixed, and earlier rehearsal methods have different inductive biases. Use the pin-only comparison to isolate whether the old check controls are allowed to change. The unprojected controls skip that solve. The optional numeric mode exposes side information to all its alternatives.
- `legacy` reruns 6.7 and logit distillation. It records the old evaluation at global prompt width and a secondary evaluation of identical checkpoints at the same batch padding as 6.8. Only the matched scores enter the comparative table. Reproducing an older result may require the original global padding.
- `controls.py` provides ungated classifiers. Each prefix uses all available teaching data. The linear models read the same pre-final features directly. Character TF-IDF uses no transformer. The script writes per-example margins separately as `control-*.json`. The final control scores use the eighth entry. Each adjacent pair must have a strictly positive first and strictly negative second margin.
- `recount.py` needs only NumPy. It checks prompt and class separation, locked settings, scores, fit budgets, rejection behavior and selection logic. It groups both orders together in paired bootstrap intervals. `courses.stall-0` in each model report is the historical diagnostic, excluded from the aggregate.

Reversing the edit tests whether the direction influences output. Comparing the sign of the scalar control with the native answer tests whether the final block adds decision value. Both controls matter when interpreting high accuracy.
