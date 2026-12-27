# Try a memory with overlapping changes

From the checkout root, use a new Python environment and the local 7.7 alpha. No network service or live customer records are used.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
D=examples/lifecycle77
python "$D/demo.py"
```

The first demo uses **structured inputs**. It shows two incompatible requests, targeted withdrawal, an upcoming default and a surviving exception. The final decision is home. The demo verifier is a fictional fixture.

## Learn from raw text

Set `MODEL` to a local dense Qwen2.5-0.5B or SmolLM2-360M base snapshot. Pick one backend. Start with a fresh output directory. The examples use a single token per choice, including its leading space.

```bash
# Apple Silicon
python -m pip install '.[apple]'
BACKEND=mlx

# Or PyTorch in a separate environment
# python -m pip install '.[evolve]'
# BACKEND=hf

O=./life-run
python "$D/demo.py" "$MODEL" --backend "$BACKEND" --out "$O"
python "$D/challenge.py" ./life-test
python "$D/study.py" "$MODEL" "$BACKEND" "$O" ./life-test/messages.json
python "$D/score.py" "$O" ./life-test "$O/traces.json"
```

The local head is a few MB. It predicts an operation on each new request. The readout never sees the scoring key, future messages or the involvement of a verifier. The grader reuses those frozen predictions in both orientations of nine histories. To include the 7.6 baseline append a directory containing its matching `gate.json` and `receiver.safetensors` to the study command. The unsafe replay is a simulation with synthetic inputs.

## Reproduce the version experiment

The optional historical replication uses two specific earlier approved 16-account courses. Set `PRIOR` to the corresponding [7.6 retention output](../temporal76/README.md) with `exports.json`, `independent.json` and the two parent files. The assignment seeds and account order are fixed in this experiment. Never apply these labels to your data.

```bash
python "$D/retention.py" setup "$O" "$PRIOR"
python "$D/retention.py" train "$MODEL" "$BACKEND" "$O" ./life-test
python "$D/retention.py" cold "$MODEL" "$BACKEND" "$O"
python "$D/retention.py" score "$O"
python "$D/transfer.py" "$MODEL" "$BACKEND" "$O"
python "$D/transfer.py" score "$O"
```

Each cold run loads numeric versions in a different process. The transfer probe deliberately forces a shipping update onto other tasks, then checks bypass. Keep generated files private. Local fixtures read hashes beside the data for convenience. Production callers must pin trusted versions and hashes separately.

[Integration and policy](../../docs/EVOLVE77.md) · [Results and limits](../../docs/EVOLVE77_RESULTS.md)
