# Reproduce the 3.4 study

[Guide](../../docs/MASTERY.md) · [Results](../../docs/MASTERY_RESULTS.md)

The offline demo, exhaustive checks, dataset preparation from local files and scoring require only the base package and NumPy. The neural study needs an Apple Silicon Mac with MLX, Metal, local full-precision Qwen3-1.7B and SmolLM3-3B checkpoints, and a fresh private directory. Use the matching checkout. Outputs include model deltas and predictions. Keep these files out of your repository.

~~~sh
python -m pip install ".[apple]"
EX="$PWD/examples/mastery"
python "$EX/demo.py"
python "$EX/certificate.py"
python "$EX/identification.py"
mkdir -m 700 "$HOME/mastery-run"
cd "$HOME/mastery-run"
mkdir data
# Supply the two pinned files locally or enable this explicit dataset download.
python "$EX/corpus.py" data cases --download
python "$EX/routes.py" data cases public --download
python "$EX/chains.py" public chains
~~~

[StepGame](https://ojs.aaai.org/index.php/AAAI/article/view/21383) is a synthetic spatial benchmark. See the [pinned files](https://huggingface.co/datasets/michaelszx/StepGame/tree/6d859381dfd518cae3f073b268aaa323bf4dcf04) and [SHA-256 checks](../curriculum/prepare.py). The optional download uses `huggingface_hub`. No calls to an external judge. The builder handles labels, so keep research roles separate when running a blind audit.

Set `QWEN` and `SMOL` to the two local model directories. Run serially. Use fresh output directories for changed configurations. The trainer skips directories with completed trial records. Partial directories must be set aside first. Allow several GB for private files in addition to the model checkpoints.

~~~sh
set -eu
export HF_HUB_OFFLINE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arch in q3 s3
do
    model="${QWEN:?Set QWEN to a local path}"
    if [ "$arch" = s3 ]; then model="${SMOL:?Set SMOL to a local path}"; fi
    python "$EX/extract.py" "$model" cases "$arch"
    python "$EX/native_fit.py" "$model" cases "$arch" --pilot
    python "$EX/native_fit.py" "$model" cases "$arch"
    python "$EX/readout.py" "$model" cases "$arch"
    python "$EX/select_receiver.py" cases "$arch" "lock-$arch"
    python "$EX/extract.py" "$model" chains "c$arch"
    python "$EX/native_fit.py" "$model" chains "c$arch"
    python "$EX/readout.py" "$model" chains "c$arch"
done
for arch in q3 s3
do
    python "$EX/audit.py" cases "$arch" public "audit-$arch" --lock "lock-$arch"
    python "$EX/audit.py" chains "c$arch" public "audit-c$arch"
done
python "$EX/verify.py" . --raw data
python "$EX/diagnose.py" .
python "$EX/replay.py" "$QWEN" chains cq3
python "$EX/replay.py" "$SMOL" chains cs3
~~~

- `cases` holds anonymized one-edge language templates, paired with their role reversals. `public` holds question paths, source labels and three checked training answers. `chains` holds direction lists generated independently of the model under test. Each path and its inverse stay together.
- `native_fit.py` updates the model's real low-rank factors via the last four decoder blocks. The prefix is shared because those earlier weights never change. The frozen output matrix is restricted to the nine answer rows for training. Only the teaching and development sets enter the optimization loop. Each trial records measurements and work at every epoch.
- `readout.py` restores each locked branch and checks its identity, evaluates all-vocabulary outputs, removes half the learned changes in each of two directions, and replays old completions. `select_receiver.py` only reads development and training keys. The selected decoder is a diagnostic. Keep the fixed decoder comparison primary.
- `audit.py` opens the evaluation keys, checks file bindings and membership, compares the learned composer with independent integer arithmetic, saves paired results and reports wins and losses. `reference` uses held-out direction labels as an explicit oracle control. Never use it for model selection.
- `verify.py` independently checks source labels, shortest lengths, step orientation and pair scores. `diagnose.py` compares pooling with copying the more confident prediction. `replay.py` checks chain checkpoint restoration and sensitivity to numerical batch shape. These last two checks are post-hoc diagnostics.
- This is a constrained research harness, distinct from the ordinary stopped-generation `RSI.mastery` workflow. The study saves unapproved deltas for replication. There is no export step.

## Use the normal Evolve workflow

For a separate, stopped-generation example with the same underlying language pairs, use the prepared `cases` directory and a local Qwen3 model. Supply `--arch s3` with the matching SmolLM3 checkpoint. This example assigns directions to digits using an explicit keypad in the prompt, with a six-token limit and a newline or EOS stop. It also partitions the 64 development prompts into 12 discovery, 12 calibration and 40 validation prompts. The supplied old-skill panels are illustrative. Replace them for your application.

~~~sh
python "$EX/make_lesson.py" cases lesson.json --arch q3
origami rsi inspect lesson.json
origami rsi run lesson.json --model "$QWEN" --backend mlx --out local-run --records
~~~

Use `--backend hf` for a supported PyTorch checkpoint. A failed final gate returns exit code 2 and keeps the evidence. Inspect that evidence before deciding what to change. The default example uses 136 steps. Use `--steps 17` to reproduce the integration check. These runs exercise the normal full vocabulary and stop checks. Their scores are separate from the nine-answer study.

## Mechanism check on SmolLM3

After the main comparison, rerun just the adaptive SmolLM3 schedules, require exact agreement with the original traces, then change which specific pairs get reintroduced. The permutation is fixed within each difficulty level and is applied only in sweeps with reviews. A second control runs the online scheduler with ordinary cross-entropy.

~~~sh
python "$EX/control.py" "$SMOL" chains cs3
python "$EX/control_report.py" chains cs3
~~~

This adds six fits and reuses already-scored examples. Interpret it as an exploratory check of the mechanism.
