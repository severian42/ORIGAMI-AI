# Teach one adapter four lessons in sequence

[Python API](../../docs/EVOLVE67.md) · [Study results and scope](../../docs/EVOLVE67_RESULTS.md)

### Quick local example

Use a supported dense causal model and a new private folder. The demo teaches three tiny eligibility rules, checks a few unfamiliar questions, rolls back a lesson, rebuilds the history and tries the adapter by itself. A veto can leave the original model active. The demonstration prints real answers, including mistakes.

~~~sh
python -m pip install '.[apple]'
D=$(mktemp -d)
python examples/memory67/demo.py /path/to/model --backend mlx \
  --history "$D/history.json" --receiver "$D/receiver.safetensors"
~~~

For Hugging Face and PyTorch install `.[hf]` and pass `--backend hf`. The history contains private teaching texts. The separate checkpoint stores adapter parameters for research. Keep both local.

### Reproduce the full study

Use the same source version and Python 3.12. Run the comparison on Apple Silicon with MLX. All inputs except the generated exercises must already be available locally. The scripts make no network requests. Do not run competing GPU jobs during timing.

1. Supply BANKING77 and CLINC150 folders. Each needs one train and one test parquet, named train*.parquet and test*.parquet. Fields are text and label for BANKING77, text and intent for CLINC150. Use original class IDs starting at zero, with BANKING77 starting at activate_my_card and CLINC150 at restaurant_reviews. Dataset ordering matters. Data preparation records the four input hashes.
2. Use the unmodified base checkpoints Qwen2.5-0.5B (060db6499f32faf8b98477b0a26969ef7d8b9987) and SmolLM2-360M (f8027fd0eaeea54caa13c31d31b9fdc459c38b49).
3. Write results to a new private location. Never reuse the final evaluation for tuning.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=examples/memory67
D=$(mktemp -d)
Q=/path/to/qwen
L=/path/to/smollm
python "$S/data.py" /path/to/banking /path/to/clinc "$D/panels"
python "$S/study.py" dev "$D/panels" "$D/runs" "$Q" "$L"
python "$S/study.py" test "$D/panels" "$D/runs" "$Q" "$L"
python "$S/recount.py" "$D/panels" "$D/runs" > "$D/report.json"
python "$S/references.py" "$D/panels" "$D/runs"
~~~

Development uses only group zero per source. An earlier development-only version omitted the distillation term and tried three later checkpoints. The final protocol gives every strategy the same six opportunities. The run reuses one model session per checkpoint, clears task state between arms and never gives the learner audit results. Each group has fresh train, guard and external rows. External inputs are encoded once per order for the evaluator. Audit scores cannot affect updates, replay sampling, order or vetoes.

- `data.py` generates intent subsets and shipping policies. It excludes previously selected intent classes from the 6.3 comparison. It uses executable cutoff checks to construct verified pairs in the ordered task. A direction is supplied.
- `study.py` writes both development choices, then one file per model, stream and order. The full comparison covers 576 runs, 2,304 lesson attempts and 55,296 training steps. Each file includes timing, selections, trial losses and margins. Raw dataset text stays in the private panels directory.
- `recount.py` needs NumPy only. It rederives rate selection, checks data identity, budgets and every promotion decision. It verifies a rejected proposal leaves external predictions unchanged. Use normal Python assertion mode. The report groups stream-level comparisons by source. For a single completed model pass qwen or smol as a third argument.
- `references.py` adds exploratory character-based classifiers and a privileged, deterministic shipping-rule reference. It also counts performance at different distances from the cutoff. No reference scores feed the training algorithm.

The fixed-work analysis matches position counts in MLX. Time-capped results use the completed prefix of a run and include work spent on unfinished proposals. The development sweep, one-off setup and independent scoring are reported separately. Small numerical changes can alter the winner or veto. The same input hashes and model revisions matter for replay.

### Eight-lesson integration test

After the main run, try the session limit. Teach four weight limits, then switch to four customer intents. The script checks the full trajectory, removes access to the lessons, reloads the adapter and compares the margins. It also tests rollback and verified history reconstruction. This reuses group one and is a diagnostic, separate from the primary estimate.

~~~sh
python "$S/endurance.py" "$D/panels" "$D/runs" "$D/extended" "$Q" "$L"
~~~

Keep the generated history, weights and reports private. They are research records, with no deployment certification.
