# Run the seven-skill continuation

Can the same Qwen3-4B adapter answer reminder questions after the memory is removed? The [primary plan](PLAN.md) is a continuation of the [six-skill study](../consolidate/README.md). The [recovery check](RECOVERY.md) is exploratory. For daily use with other data start at the [developer guide](../../docs/HOMEOSTASIS102.md).

### Prerequisites

Install the local source checkout with the Apple extra. Keep all inputs, generated prompts, output records and weights in a private directory outside the repository. Use an unchanged, verified copy of the earlier study with its active native skills and the same local model revision. Set the following shell variables.

| Variable | Required value |
| --- | --- |
| `MODEL` | Local Qwen3-4B snapshot used to train the course |
| `OLD` | Existing study with `course.json`, `evolve/`, `wave1.json` through `wave3.json`, `continuation/parent/` and `continuation/refit.json` |
| `CLINC` | Same CLINC150 data_full.json revision recorded in the parent course |
| `STUDY` | New private output directory that does not yet exist |

Use absolute paths. Run from this example directory. The original course used MLX. The scripts also accept `--backend hf` with a matching HF-trained course. A different course can fail prerequisites, including the required approved parent.

```bash
set -eu
umask 077
mkdir "$STUDY"
cp "$OLD/course.json" "$STUDY/"
cp -R "$OLD/evolve" "$STUDY/"
python panels.py "$OLD" "$STUDY" "$CLINC"
shasum -a 256 *.py *.md "$STUDY/inputs.lock" > "$STUDY/source.lock"
for arm in balanced relational full anchor engram predict no_memory
do
    shasum -a 256 -c "$STUDY/source.lock"
    python run.py "$MODEL" "$OLD" "$STUDY" "$arm"
done
python supplement.py "$MODEL" "$OLD" "$STUDY" recovery
python supplement.py "$MODEL" "$OLD" "$STUDY" auto
python verify_run.py "$MODEL" "$OLD" "$STUDY"
python score_homeostasis.py "$OLD" "$STUDY"
```

Each training process reads the same parent and fresh optimizer. A failed qualification is a valid result. The automatic replay tests the specific zero-step memory decision observed on this course. It stops if that expectation fails. The verification script checks training traces, actual exposure order, time limits, inherited baselines and artifact reloads before scoring. It expects all seven arms and both supplements. Never rerun against the same panels to force an export.

### Read the output

Each branch writes a private `record.json`, an aggregate `review.html` and only the exports that passed. The `reference` and `observation` arrays contain raw parent and proposal answers, including rejected proposals. `memory_before` and `memory_after` show the effect of attaching the memory to the parent and proposal. Only the parent plus memory can earn that separate qualification. Outputs on the outside panel cannot release any artifact.

`cold.json` records exact cold predictions. `summary.json` gives per-skill matched gains, losses, complete families, retained scores and actual costs. Primary success requires a cold, approved, memory-free candidate, at least one net new reminder family and no lost correct old answers. The exploratory recovery test has no vote in the primary comparison.

This is a local research protocol. The outside labels live in a separate file in the private study. Preparation creates and hashes that file. Only the final scoring process reads its contents for evaluation. The scripts enforce the sequence by convention and recorded checks. Use a separate custodian for stronger blinding. All timings depend on the hardware and software environment.

### Inspect the results offline

```bash
python report.py "$STUDY" "$STUDY/review"
python challenge.py "$STUDY"
```

Open `review/index.html` for a local comparison. It links each proposal to its aggregate review. The optional challenge replays the recorded strict-controller failure with 19 deliberately inconsistent fields, one at a time, recomputing the digest for each edit. It expects the specific recorded rollback and successful memory gate. A different course need not exhibit this failure. Passing these tests does not certify the truth of externally supplied labels or prevent a coordinated forgery of records and trust anchors.
