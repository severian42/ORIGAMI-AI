# Will this instruction expire?

Use the local 7.6 alpha checkout. From the repository root, choose one of the two environments. Use a dense local Qwen2.5-0.5B or SmolLM2-360M base snapshot with both tokenizer and weights.

```bash
python -m venv .venv
source .venv/bin/activate

# Apple Silicon
python -m pip install '.[apple]'
python examples/temporal76/demo.py "$MODEL" --backend mlx --out ./demo-head

# Alternatively, PyTorch in its own environment
python -m pip install '.[full-test]'
python examples/temporal76/demo.py "$MODEL" --backend hf --out ./torch-head
```

Set `MODEL` to your local snapshot directory first. Use a new output directory or omit `--out` for an in-memory trial. A successful fit prints the development check and four example proposals. Read `override, usual, usual` as “apply the exception once, then use the saved preference again.” A `revise` entry is a request for independent checking. No order is sent. The demo trains a temporal readout only. To change a preference you also need an approved [7.4 skill](../internalize74/README.md) and [a verifier](../../docs/EVOLVE76.md).

## Reproduce the study

Use one model and backend throughout. After the MLX demo above, set `D=examples/temporal76` and `O=./demo-head`. Use `hf` and the PyTorch output directory for the other backend. Keep the held-out files away from training.

```bash
python "$D/challenge.py" ./challenge
python "$D/evaluate.py" predict "$MODEL" mlx "$O" ./challenge/messages.json
python "$D/evaluate.py" score "$O" ./challenge/key.json
```

A final optional directory argument to `predict` enables the earlier baseline. It must contain the 7.5 `router.safetensors` and its matching `gate.json`. The lexical baseline drops all native features. The flat baseline sees the same measurements and predicts the entire path as a single class. The shuffled control breaks message-to-path correspondence.

For the historical retention experiment, supply `PRIOR`, a trusted [7.5](../applicability75/README.md) blind input directory containing `inbox.json`, `skill0.safetensors` and `skill1.safetensors` for the same model and backend. This benchmark assumes exactly the two fictional 16-person courses and their original 7.4 assignment seeds. Never regenerate verification truth this way for real users.

```bash
python "$D/retention.py" prepare "$O" "$PRIOR"
python "$D/retention.py" apply "$MODEL" mlx "$O" "$PRIOR"
python -I "$D/retention.py" cold "$MODEL" mlx "$O"
python "$D/retention.py" score "$O"
python "$D/isolated.py" train "$MODEL" mlx "$O"
python "$D/isolated.py" cold "$MODEL" mlx "$O"
python "$D/isolated.py" score "$O"
```

Run with ordinary Python assertions enabled. The two cold commands use new processes. The isolated score gives branch count, then for each group of phrasings the original and revised hits, changed-account denominator, original unchanged-account hits, losses, raw record changes, admitted prompt count and hits on those admitted. Logs and digests here are local test fixtures. In a real app, authorize receipt versions and get hashes from a separate trusted registry.

[Integration contract](../../docs/EVOLVE76.md) · [Study results](../../docs/EVOLVE76_RESULTS.md)
