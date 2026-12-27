# Teach a model which skill to use

A person can get parcels at home, have repairs done at the store and take lessons at home. Asking where they get repairs and asking **who** does those repairs should produce very different behavior. Try the [receiver](../../docs/EVOLVE78.md) with three fictional relationships. [Read the measurements](../../docs/EVOLVE78_RESULTS.md) before enabling any automatic read.

## Run the small example

Start from the root of the 7.8 source distribution or checkout, using Python 3.12. Use a local dense Qwen2.5-0.5B or SmolLM2-360M base snapshot. Set `MODEL` to the directory containing the model and tokenizer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[apple]'
BACKEND=mlx

# Alternatively, in a separate environment for PyTorch
# python -m pip install '.[evolve]'
# BACKEND=hf

export HF_HUB_OFFLINE=1
D=examples/scope78
O=./my-scope-run
mkdir "$O"
python "$D/demo.py" "$MODEL" --backend "$BACKEND" --out "$O/router"
```

That trains the selector and prints proposals. Read **relations** to see which memories it would request. No skill values are loaded yet. The selection margin is a score difference. It is possible to be confidently wrong.

## Give it real numeric skills

```bash
python "$D/skills.py" "$MODEL" "$BACKEND" "$O/bank"
python "$D/demo.py" "$MODEL" --backend "$BACKEND" --skills "$O/bank"
```

This trains removable rank-one updates on synthetic records for two groups of 16 people. The second command fits a new selector for the demonstration. Each line shows the proposal, the result after the authority and probe checks, and the answer if one exists. `False` means two sites differ. `None` means no answer from this component. A rejected update stays absent. Inspect the attempt history in `bank/skills.json`.

## Reproduce the two evaluations

The primary study reloads the first saved head. Keep the scoring key separate until every model has written its predictions. Use a fresh output folder for each model and backend.

```bash
python "$D/challenge.py" "$O/panel"
python "$D/study.py" "$MODEL" "$BACKEND" "$O/router" "$O/bank" "$O/panel/messages.json"
python "$D/score.py" "$O/router" "$O/panel" > "$O/results.json"

python "$D/guard.py" generate "$O/second"
python "$D/guard.py" "$MODEL" "$BACKEND" "$O/router" "$O/bank" "$O/second"
python "$D/guard.py" score "$O/router" "$O/second"
```

`blind.json` contains live decisions, model scores, controls and individual probe outcomes. `followup.json` compares the first head, additional contrasting questions and the optional guard. This example intentionally reads all approved synthetic records in the offline comparison. A live app should use the bounded bank interface. Keep your own verification records, subject data, artifacts and access policy private. The example trusts its local manifest and fabricated verifier. Replace both in an application.
