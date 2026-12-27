# Diagnose the failed part of a model pipeline

Run from the source distribution or the checkout. Use a fresh directory for each model and backend. [What the library does](../../docs/EVOLVE79.md) · [What the tests found](../../docs/EVOLVE79_RESULTS.md).

## One minute, no LLM required

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
D=examples/credit79
python "$D/demo.py"
```

The demo replays four outcomes from a Qwen case. Releasing a text check alone returns the right word from the wrong memory. Switching the selector alone gives no answer. Both together read the right relationship. Withhold one observation and the full diagnosis is incomplete.

## Rebuild the local study

Choose a local dense Qwen2.5-0.5B or SmolLM2-360M base snapshot and set `MODEL` to its directory. We used Python 3.12. Use one backend per environment. The fitting example needs the demo extra for its small tree model. Saved policies predict with NumPy.

```bash
# Apple Silicon
python -m pip install '.[apple,demo]'
BACKEND=mlx

# Alternatively in a separate environment for PyTorch
# python -m pip install '.[evolve,demo]'
# BACKEND=hf

export HF_HUB_OFFLINE=1
D=examples/credit79
O=./credit-run
mkdir "$O"
python "$D/panel.py" "$O/panel"
python "$D/fit.py" "$MODEL" "$BACKEND" "$O/run"
python "$D/native.py" "$MODEL" "$BACKEND" "$O/run" "$O/panel"
python "$D/evaluate.py" fit "$O/run" "$O/panel"
python "$D/evaluate.py" conditional "$O/run" "$O/panel"
python "$D/evaluate.py" predict "$O/run" "$O/panel"
python "$D/evaluate.py" score "$O/run" "$O/panel" > "$O/results.json"
python "$D/live.py" "$MODEL" "$BACKEND" "$O/run" "$O/panel"
```

The first training command rebuilds the two [7.8 selectors and skill banks](../scope78/README.md) from scratch. In our study we reused those approved assets for the first 32 accounts. Supply the appropriate trusted local 7.8 controller folder as an optional last argument to `fit.py` to do the same. Rebuilds can differ across hardware, packages or precision. Never manually mark a rejected asset as approved.

- **native.py** measures two selectors and two sets of probes against the same frozen model. It only reads panel text. This synthetic lab has permission to inspect every enrollment.
- **evaluate.py** fits before seeing new panel labels. `fit` learns an unsolicited intervention policy. `conditional` trains a different policy to be used only after independent failure confirmation. Save predictions for all systems before opening the test key with `score`. Grading all 16 combinations uses a factored replay, with an explicit unavailable state.
- **live.py** reloads the receivers, makes actual requests and rechecks 16 full intervention tables. Optionally append the local `external-113.json` produced by the [BANKING77 preparation script](../inheritance61/data.py). Those messages measure unrelated memory access, not banking-intent accuracy.
- **Inspect** `selection.json` for unverified policy admission, `conditional.json` for the failure-only fit and `live.json` for individual attempts. In `results.json`, `new.arms.failed.gained` counts verified rescues. The raw `lost` and `after` fields always describe applying suggestions indiscriminately. For verified failure-only operation count `before + gained`. A zero loss count inside a failure-only calibration slice is automatic. It cannot justify unchecked use.

All verifiers in the sample use artificial account records or predetermined expected operations. No model validates itself. Keep records, labels and policies private. The research harness uses trusted local manifests and direct internal calls to measure counterfactuals. A service must authorize access before any read, isolate work, enforce retention and keep only independently approved changes. No script changes a base checkpoint.

## When the same trace needs two different repairs

After the primary test, run `python "$D/resolve.py" "$O/run" "$O/panel"`. This optional post-hoc analysis groups identical pre-repair observations to measure ambiguity. It checks whether reading an authorized restored branch before choosing a probe pair would help. The output compares the learned proposal, conventional model and fixed alternative. Only use the new read inside an independently authorized task. Extra probes cost tokens. The evenly budgeted shuffled control is a single deterministic permutation.
