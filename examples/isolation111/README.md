# Replaying interference isolation

[Usage](../../docs/ISOLATION111.md) · [Findings](../../docs/ISOLATION111_RESULTS.md) · [Plan](PLAN.md)

In an environment with this checkout installed, the following commands exercise a transparent positive control and check the published aggregate arithmetic and bootstrap intervals. Neither downloads a model.

~~~bash
python examples/isolation111/demo.py
python examples/isolation111/recount.py
~~~

For a private replication, first follow the [11.0 study instructions](../nexus11/README.md) for both models including the extra challenge. Use the original frozen, first scheduled path. ROOT holds those files including training.json, extra and the inkling and qwen folders. That old extra challenge is now calibration. Do not call its scores independent. Keep the previous application veto in force.

Set CLINC to a local CLINC150 data_full.json, INKLING and QWEN to the checkpoint directories and STUDY to a new, private directory outside the checkout. Use an English time locale. Use the same model files, backends and installed versions for both captures of each model. Never run both checkpoints concurrently. Check memory before running.

~~~bash
umask 077
mkdir "$STUDY"
python examples/isolation111/panels.py "$ROOT" "$CLINC" "$STUDY/fresh"
python examples/isolation111/fit.py "$ROOT" "$STUDY/policies"
python examples/nexus11/capture.py "$INKLING" "$STUDY/fresh" "$STUDY/fresh/inkling"
python examples/nexus11/capture.py "$QWEN" "$STUDY/fresh" "$STUDY/fresh/qwen"
python examples/isolation111/score.py "$ROOT" "$STUDY/fresh" "$STUDY/policies" "$STUDY/results"
python examples/isolation111/verify.py "$ROOT" "$STUDY/policies" "$STUDY/results" "$STUDY/check.json"
python examples/isolation111/replay.py "$ROOT" "$STUDY/fresh" "$STUDY/results" "$STUDY/replay"
python examples/isolation111/recount.py --study "$STUDY" --out "$STUDY/counts.json"
~~~

The study scripts assert the original model-specific opportunity counts and rejected export outcomes. They are replication checks. Use Nexus directly for new tasks. The two passes over a cached bank do not cause additional decoder calls. Captures are label blind. Keep the policy lock before scoring. File digests detect accidental changes within a trusted local environment. They are not evidence of third-party sealing. Treat results, rejected revisions and journals as private.

The fit and score scripts are intentionally separate. The former uses only earlier evidence. The scorer opens the new labels, compares every preselected arm and writes per-example signed margins. The stored NPZ keys use variant, panel and method. Recount verifies consistency of public counts, while verify checks the private row-level records. Replay reconstructs the original event history with a larger read cap and verifies that the library produces the same decisions as the study. It deliberately refuses to write failed serving candidates.
