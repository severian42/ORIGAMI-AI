# Reproduce the checkpoint comparison

This study asks whether changing **which point in training gets evaluated** improves the retained assistant. For integrating the feature with your own data, use the [short Python guide](../../docs/WINDOWS103.md). For the scientific protocol see [primary plan](PLAN.md), [separate recovery diagnostic](REVISIT.md) and [results](../../docs/WINDOWS103_RESULTS.md).

## Check the published arithmetic in seconds

From the root of a checkout, run `python examples/windows103/recount.py` with Python 3.10 or later. It reads [per-skill counts](../../benchmarks/windows103.json), substitutes the parent for blocked updates and recomputes the paired win criteria. The separate recovery experiment stays outside this calculation. The counts cannot establish prompt quality, checkpoint identity or the truth of the original labels. Follow the full protocol below to check the model itself.

## Inputs

The public scripts require the local parent course and verified weights. They contain no private training records or pretrained weights. Install the 10.3 checkout with `python -m pip install '.[apple]'`. Use absolute paths. Run the commands below from this directory.

| Variable | Meaning |
| --- | --- |
| `MODEL` | Local Qwen3-4B snapshot used by the parent |
| `OLD` | The [10.1 study](../consolidate/README.md), with `course.json`, waves 1–3 and the cold-verified parent in `continuation/` |
| `PREVIOUS` | The [10.2 study](../homeostasis102/README.md), with `prompts.json`, `inputs.lock`, `course.json`, `evolve/` and the previous recovery record |
| `CLINC` | The same CLINC150 `data_full.json` file as in the original course |
| `STUDY` | A new private directory outside the repository |

The main comparison needs the 10.2 panels and ledger but can skip the previous recovery run. Use the same model, backend and approved parent. A different course can legitimately fail these prerequisites.

## Freeze, train and score

~~~bash
set -eu
umask 077
mkdir "$STUDY"
cp "$PREVIOUS/course.json" "$STUDY/"
cp -R "$PREVIOUS/evolve" "$STUDY/"
python study.py prepare "$OLD" "$PREVIOUS" "$STUDY" "$CLINC"
shasum -a 256 *.py *.md "$STUDY/inputs.lock" > "$STUDY/source.lock"

for seed in 1031 1032 1033
do
  case "$seed" in
    1031) modes='epoch adaptive loss' ;;
    1032) modes='adaptive loss epoch' ;;
    1033) modes='loss epoch adaptive' ;;
  esac
  for mode in $modes
  do
    shasum -a 256 -c "$STUDY/source.lock"
    python study.py fit "$MODEL" "$OLD" "$STUDY" "$mode" "$seed"
  done
done

python revisit.py "$MODEL" "$OLD" "$PREVIOUS" "$STUDY"
python audit_study.py "$MODEL" "$OLD" "$PREVIOUS" "$STUDY"
python score_study.py "$OLD" "$PREVIOUS" "$STUDY"
~~~

Run the loop in Bash or a POSIX shell. To omit the separate recovery experiment, skip `revisit.py` and add `--primary-only` to **both** final commands. A matching PyTorch course can use `--backend hf` for fitting and auditing, in primary-only mode. The historical recovery replay is MLX-specific.

## Interpreting the records

- Training reads only the unlabeled outside prompts. The final scoring command validates the key digest, exact prompt order and cold predictions before using any outside answers. The key is kept separate by procedure. Give it to a different custodian for stronger separation.
- The verifier compares every adapter identifier, batch, measured loss and training weight across each seed. It also verifies private records against the trusted source and checks independent export gates. Changes in generation length or post-approval verification can change total work.
- A blocked branch still has private candidate outputs. Deployment scores use the original parent when blocked. These are distinct estimands. Never retry on the same audit or promote a candidate from its outside score.
- In `summary.json`, each method has per-seed scores and an equal-weight mean. The descriptive sensitivity interval resamples the seven skill totals with all three seeds paired. It cannot establish a population effect. Labels and prompts are shared across seeds.
- Store the parent digests and the generated `source.lock` independently. Keep the raw records private. Rejected candidates do not export weights.

## Optional diagnostic around the approved step

The [adjacent checkpoints experiment](NEIGHBORS.md) is specific to the 1032 run in this study. It uses additional compute. Run these commands in separate processes after the main audit, from this directory. The first command temporarily instruments training in its own process, collects answers and stops before any audit or export. Never use this diagnostic to choose a different adapter.

~~~bash
python neighbors.py run "$MODEL" "$OLD" "$STUDY"
python neighbors.py report "$STUDY"
~~~
