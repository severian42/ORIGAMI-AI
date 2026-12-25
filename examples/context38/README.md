# Same words, different answer

Can a frozen model tell who received a warning? Can it track the last change to a support ticket? Run one task first. From the repository root, in a Python 3.12 environment with a local, supported checkpoint, choose one backend.

```sh
python -m pip install '.[apple]'
python examples/context38/local.py "$MODEL" --backend mlx --task records
```

```sh
python -m pip install '.[evolve]'
python examples/context38/local.py "$MODEL" --backend hf --task records
```

Set `MODEL` to the absolute path of the local checkpoint. The demo caps model weights at 8 GB, uses CPU for HF, and needs single-token ` no` and ` yes` answers. Choose `records`, `roles`, `keys` or `turns`. Add `--crossed` **only** for the four-prompt exclusive assignment experiment. The demo makes temporary synthetic data. The default demo uses the first panel even with `--crossed`. The second study below uses a different final panel.

Read `accepted`, `explanation` and `correct / total` together. A rejection uses the incumbent. The ordinary demo prints 512 **individual** decisions, while the study also scores 256 **pairs**. The crossed version prints 128 assignments. [Contract and examples](../../docs/CONTEXT38.md) · [Findings](../../docs/CONTEXT38_RESULTS.md)

## Reproduce the two studies

Use an Apple environment as above, a fresh writable directory for `RUN`, and local Qwen3-1.7B and SmolLM3-3B model directories in `QWEN` and `SMOL`. Start in the checkout. Budget several GB for private activations. Keep them out of source control. Capture once per model and panel. The two report invocations split confirmation from final evaluation. Preserve the seal and gate files before scoring.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
D="$PWD/examples/context38"
mkdir "$RUN"
cd "$RUN"
python "$D/data38.py" cases
python "$D/capture38.py" cases "$QWEN" q3
python "$D/capture38.py" cases "$SMOL" s3
python "$D/lock38.py" . locked
python "$D/report38.py" . locked gates.json
python "$D/report38.py" . locked gates.json --audit results.json
python "$D/verify38.py" .
python "$D/local.py" "$QWEN" --backend mlx --root . --task records --replay q3

mkdir second
python "$D/fresh38.py" cases second/cases
cd second
python "$D/capture38.py" cases "$QWEN" q3
python "$D/capture38.py" cases "$SMOL" s3
python "$D/grid38.py" . locked
python "$D/grid_report38.py" . locked gates.json
python "$D/grid_report38.py" . locked gates.json --audit results.json
python "$D/verify38.py" . --crossed
python "$D/local.py" "$QWEN" --backend mlx --crossed --root . --task roles --replay q3
python "$D/lexical38.py" . lexical.json
```

`--replay` compares the live public API to stored decisions, including the fallback. The verification script uses separate label and outcome counting code with shared file readers. The additional lexical baseline was designed after the other comparisons. These scripts use internal helpers pinned to this checkout.
