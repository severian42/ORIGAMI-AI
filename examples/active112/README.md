# Reproduce active discovery

Read the [walkthrough](../../docs/ACTIVE112.md), [plan](PLAN.md) and [method lock](METHODS.md). To recheck published counts and bootstrap intervals from a development install, run `python examples/active112/recount.py`. To see one successful, simulated review through the library, run `python examples/active112/demo.py`.

## Model study

Use the first scheduled path from the [11.0 study](../nexus11/README.md) including extra, and the archived fresh folder from the [11.1 replication](../isolation111/README.md). ROOT points at 11.0. PREVIOUS points at the 11.1 fresh folder. CLINC is the local CLINC150 data_full.json. Use the same frozen checkpoints and MLX installation. Set ACTIVE to a new private directory outside the checkout. Avoid simultaneous model loads.

~~~bash
umask 077
mkdir "$ACTIVE"
app=examples/active112
python "$app/panels.py" "$ROOT" "$PREVIOUS" "$CLINC" "$ACTIVE/fresh"
python "$app/develop.py" "$ROOT" "$PREVIOUS" "$ACTIVE/tuning.json"
python examples/nexus11/capture.py "$INKLING" "$ACTIVE/fresh" "$ACTIVE/fresh/inkling"
python examples/nexus11/capture.py "$QWEN" "$ACTIVE/fresh" "$ACTIVE/fresh/qwen"
python "$app/fit.py" "$ROOT" "$ACTIVE/fresh" "$ACTIVE/policies"
python "$app/score.py" "$ROOT" "$ACTIVE/fresh" "$ACTIVE/policies" "$ACTIVE/results"
python "$app/verify.py" "$ROOT" "$ACTIVE/fresh" "$ACTIVE/policies" "$ACTIVE/results" "$ACTIVE/verify.json"
python "$app/recount.py" --study "$ACTIVE" --out "$ACTIVE/counts.json"
~~~

Access to oracle.json belongs to the simulated application. The selector receives one verdict per review. The script computes the policies and records the query prefixes before score.py opens sealed.json. Application checks, a direct solve and a replay from cached observations are distinct checks on the same evidence. Local digests provide change detection, with no third-party blind custody. For a stronger trial put review and qualification in separate services and pre-register those services' data access.

The study assumes the pre-existing model-specific paths. For your own model start with Nexus, application-defined opposing cases and a verifier. Treat NPZ arrays, pools, histories and generated revision files as private. No original user or benchmark text is distributed in the aggregate.

## Exploratory paired wording check

Reuse the exact saved policies, re-render the same 432 eligible questions in the review style and add one more observation per case. The two verification scripts separately compare the attainable range with enumeration. The second also exercises the installed session API. Run in the same private study directory.

~~~bash
python "$app/diagnostic.py" "$ROOT" "$ACTIVE" --prepare
python examples/nexus11/capture.py "$INKLING" "$ACTIVE/format" "$ACTIVE/format/inkling"
python examples/nexus11/capture.py "$QWEN" "$ACTIVE/format" "$ACTIVE/format/qwen"
python "$app/diagnostic.py" "$ROOT" "$ACTIVE"
python "$app/ranges.py" "$ROOT" "$ACTIVE"
~~~
