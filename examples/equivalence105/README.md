# Compare three ways to keep a checkpoint

[Developer guide](../../docs/EQUIVALENCE105.md) · [Study plan](PLAN.md) · [Measured results](../../docs/EQUIVALENCE105_RESULTS.md)

Run `python examples/equivalence105/demo.py` with origami-local 11.4.1 installed for a model-free receiver example.

From a checkout run `python examples/equivalence105/recount.py` to check the paired arithmetic without a model. It uses [per-skill counts](../../benchmarks/equivalence105.json). Reproducing the model itself requires the original inputs below.

## Model study

Install the checkout with `python -m pip install '.[apple]'` on Apple Silicon. Use absolute paths, a dedicated local environment and a new private working directory. Check out the [10.1 parent course](../consolidate/README.md), [10.2 teaching panel](../homeostasis102/README.md) and [10.3 exclusions](../windows103/README.md). You need the local files and the verified, matching parent adapter. The repository contains no study weights.

| Variable | Value |
| --- | --- |
| MODEL | Qwen3-4B model directory matching the parent |
| OLD | 10.1 directory with waves 1–3, course and continuation |
| PREVIOUS | 10.2 directory with prepared prompts and input lock |
| WINDOWS | 10.3 directory with the prepared panel, input lock, course and Evolve ledger |
| TRACKING | 10.4 [tracking directory](../tracking104/README.md) with panel and input lock for exclusions |
| CLINC | Original CLINC150 data file pinned in the course |
| STUDY | New private directory for 10.5 |

Run from `examples/equivalence105` in Bash. The training script reads only unlabeled outside prompts. Keep the key away from the operator making decisions. This is procedural separation. A separate custodian provides stronger protection.

~~~bash
set -eu
umask 077
mkdir "$STUDY"
cp "$WINDOWS/course.json" "$STUDY/"
cp -R "$WINDOWS/evolve" "$STUDY/"
python study.py prepare "$OLD" "$PREVIOUS" "$WINDOWS" "$TRACKING" "$STUDY" "$CLINC"
shasum -a 256 *.py PLAN.md "$STUDY/inputs.lock" > "$STUDY/protocol.lock"

for seed in 1051 1052 1053
do
  case "$seed" in
    1051) modes='receiver validation_loss training_loss' ;;
    1052) modes='validation_loss training_loss receiver' ;;
    1053) modes='training_loss receiver validation_loss' ;;
  esac
  for mode in $modes
  do
    shasum -a 256 -c "$STUDY/protocol.lock"
    python study.py fit "$MODEL" "$OLD" "$STUDY" "$mode" "$seed"
  done
done

python audit_study.py "$MODEL" "$OLD" "$STUDY"
python minimum.py "$OLD" "$STUDY" --model "$MODEL"
python score_study.py "$OLD" "$STUDY"
python minimum.py "$OLD" "$STUDY"
python diagnose.py "$OLD" "$STUDY"
python verify_changes.py "$OLD" "$STUDY"
~~~

The [supplemental check](MINIMUM.md) tests absolute minimum validation loss. Run the first minimum command before scoring. It verifies reuse or pays for a full refit and cold check where needed.

For a matched PyTorch course use `--backend hf` with the fit, audit and minimum model commands. The published comparison is specific to MLX. A different starting model, numerical backend or course may fail the parent check. The audit checks the report replay, model lineage, approved bundle identities, full training traces, probe readings, matched position counts and cold responses. The scorer checks the outside key and exact prompt order before using labels. Neither process can certify that a dataset label is objectively true.

## Reading the results

In `summary.json`, `proposal` describes the development winner even after a veto. `retained` uses the original parent for a rejection. The paired test uses retained outcomes. A family requires four correct requests. The two weaker protocols that often overstate progress would count individual answers alone or erase regressions by subtracting them from gains. Inspect earlier losses separately. No audit retries or automatic changes to serving are part of this example.

## Check whether the probes tracked generation

Run `python calibration.py "$OLD" "$STUDY"` here to compare the sign of every nominated development margin with actual, checker-graded generation. The second table compares predicted earlier losses with actual earlier losses. A false alarm predicts a regression that did not occur. A miss is an earlier correct answer that broke without a corresponding margin alert. Repeated weights are counted only once. This secondary analysis was added after the first two internal decisions. It never changes a nomination or a gate.

The additional `observed_baseline` sensitivity calculation replaces the parent margin sign with the parent’s actual graded answer on these same fixed nominees. It was proposed after observing a tied parent token. It costs no new model calls and never reranks the candidates. It is a diagnostic on these nominees, not a validation of a different selector.

Once scoring has finished, run `python boundaries.py "$STUDY"` to locate earlier regressions by task, question format and read versus edit direction. This is a post-hoc breakdown of the same responses. It cannot reselect weights.
