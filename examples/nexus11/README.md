# NEXUS decision study

Start with [the developer walkthrough](../../docs/NEXUS11.md). The [plan](PLAN.md) defines the test before scores. The [results](../../docs/NEXUS11_RESULTS.md) explain what can be inferred.

Use an empty private directory outside the repository. Set ROOT to that directory, CLINC to the local CLINC150 data_full.json in its original split format, and MODEL to a local checkpoint. The experiment uses the test utterances only as an external probe. No records, weights or logs are distributed. Do not upload the run directory.

~~~bash
python -m pip install '.[apple]'
mkdir -m 700 "$ROOT"
python examples/nexus11/desk.py "$CLINC" "$ROOT"
python examples/nexus11/check_inkling.py "$MODEL"
python examples/nexus11/capture.py "$MODEL" "$ROOT" "$ROOT/inkling"
python examples/nexus11/run.py "$ROOT" "$ROOT/inkling"
python examples/nexus11/score.py "$ROOT" "$ROOT/inkling"
python examples/nexus11/audit.py "$ROOT" "$ROOT/inkling" "$CLINC"
python examples/nexus11/cold.py "$MODEL" "$ROOT" "$ROOT/inkling"
~~~

For replication rerun capture through cold with a new model and output directory. Use the same input bank. Skip the Inkling-specific kernel checks on other models. On a compatible dense PyTorch model use `.[hf]` and add `--backend hf` to capture. For a strict comparison, lock **every** model's decisions before running either score command.

Capture reads unlabelled individual prompts in hash order. It checkpoints every 32 calls. Retry the identical command after an interruption with the same code, model, inputs and package versions. Final scores are computed from an immutable nomination file and disjoint evaluation labels. The lock records accidental changes. Use a separate evaluator and access controls if you need an adversarial split. The audit is an independent calculation on the same underlying data. Sensitive files include model representations, prompts, corrections, predictions and training journals.

The reference implementation runs 20 orders × 10 lessons × 7 update branches. The frozen control needs no training. One ledger is replayed through the public API and the serving artifact is checked after another model load. All comparisons on a given model share exactly the same frozen measurements. Each arm is charged the full collection when considered independently. Control timings exclude the common scoring and audit passes. Faster execution of one solve is not the same as cheaper end-to-end training.

For a much smaller live example use `python examples/nexus11/local.py "$MODEL" new-private-folder`. No data file is required.

Run `python examples/nexus11/recount.py` to check the public count tables offline.

## Follow-up export audit

This check uses one separate panel after the main study. For the two run folders above, create the panel once. Use the corresponding model path for each directory.

~~~bash
python examples/nexus11/challenge.py "$ROOT/extra"
python examples/nexus11/capture.py "$MODEL" "$ROOT/extra" "$ROOT/extra/inkling"
python examples/nexus11/qualify.py "$ROOT" inkling
~~~

For Qwen replace both occurrences of inkling and use its checkpoint. A refusal is an expected outcome. See the [qualification plan](QUALIFICATION.md). The original study measured internal promotion. The current code requires the separate export check even when a training gate passes.
