# Learn the buttons

```sh
python -m pip install .
python examples/dynamics39/local.py
```

Run from the repository root. The demo takes no model and needs no download beyond package dependencies. It asks a simulator to grade short sequences, shows two orders with different answers, then asks additional questions about aliases. The simulator supplies the target behavior. It never hands its transition code to the learner.

For a supported local model, set `MODEL` to its absolute checkpoint path. Use either of the following in a fresh Python 3.12 environment.

```sh
python -m pip install '.[apple]'
python examples/dynamics39/local.py --model "$MODEL" --backend mlx
```

```sh
python -m pip install '.[evolve]'
python examples/dynamics39/local.py --model "$MODEL" --backend hf
```

A failed language check is expected on the tested checkpoints. Compare the canonical prediction with the answer on unfamiliar phrases. See the [API and assumptions](../../docs/DYNAMICS39.md) and [results](../../docs/DYNAMICS39_RESULTS.md).

## Reproduce the research runs

Use a clean working directory named by `RUN`. The first stage requires PyTorch for the learned recurrent controls. The separate language capture requires Apple Silicon, MLX, and local Qwen3-1.7B and SmolLM3-3B checkpoints in `QWEN` and `SMOL`. Set `CPU` to the absolute Python executable in the Evolve environment and `APPLE` to the one in the Apple environment. Install this checkout in both. For a symbolic run only, stop after `transfer.py`. Keep generated activations private.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
D="$PWD/examples/dynamics39"
mkdir "$RUN"
cd "$RUN"
"$CPU" "$D/worlds.py" cases
"$CPU" "$D/compare.py" cases fixed
"$CPU" "$D/inquiry.py" queries
"$CPU" "$D/transfer.py" . transfer
"$CPU" "$D/expressions.py" phrases
"$APPLE" "$D/language.py" capture . --name q3 --model "$QWEN"
"$APPLE" "$D/language.py" capture . --name s3 --model "$SMOL"
"$CPU" "$D/language.py" lock .
"$CPU" "$D/language.py" verify .
"$CPU" "$D/audit.py" . results.json
"$APPLE" "$D/language.py" replay . --name q3 --model "$QWEN"
"$APPLE" "$D/language.py" replay . --name s3 --model "$SMOL"
"$CPU" "$D/supplement.py" . extra.json
"$CPU" "$D/../context38/data38.py" cases38
"$CPU" "$D/regression.py" . cases38 regression.json
```

- `fixed` stores development choices, per-example predictions and the independent constraint solver. It includes a no-model negative control on an overwrite task.
- `queries` stores every question, bit and surviving count. `transfer.py` independently reconstructs all 256 transcripts, including generic program guesses when no certificate exists.
- `locked` stores language predictions before opening confirmation and protection answers. Preserve its seal and `gates.json` before the final recount.
- `results.json` contains the two primary experiments and the language extension. `transfer.json`, `extra.json` and `regression.json` are explicitly supplemental. The interactive fallback uses extra endpoint queries on the evaluation vocabulary. The regression uses the old route data with an explicit command parser.

Seeds and comparison grids are in the scripts. The results are conditional on the simulator family and chosen checkpoints. These research scripts also use internal helpers from the same source version.
