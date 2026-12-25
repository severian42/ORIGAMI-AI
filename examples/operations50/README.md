# Dispatch lab

Start with the [one-skill walkthrough](../../docs/UNIFIED50.md). For a longer job, from this directory run `python tasks.py lesson.json --mode transfer` and use `origami job ui lesson.json --model /path/to/local/model --out private-run`. `python checkers.py` tests alternative and incorrect outcomes without a model.

## Reproduce the comparison

Use a fresh private directory for `RUNS` outside the repository. Set `QWEN` to the local Qwen2.5-0.5B checkpoint and `SMOL` to SmolLM2-360M. The examples below use native MLX. Do not put logs or weights under source control.

~~~sh
mkdir -p "$RUNS"
for seed in 42 73
do
  for name in qwen smol
  do
    model="$QWEN"
    if [ "$name" = smol ]; then model="$SMOL"; fi
    dir="$RUNS/$name-$seed"
    if [ "$seed" = 42 ]; then
      for n in 1 2
      do
        python -u run.py "$model" "$dir" --seed "$seed" --pause "$n" >> "$dir.log"
      done
    fi
    python -u run.py "$model" "$dir" --seed "$seed" >> "$dir.log"
    python -u run.py "$model" "$dir" --seed "$seed" --replay >> "$dir.log"
  done
done
python report.py "$RUNS"/*-42 "$RUNS"/*-73 > "$RUNS/summary.json"
~~~

`run.py` uses study mode, one three-round training budget per treatment. `--backend hf` selects PyTorch for a separate run. The RSS field follows the platform's resource units. The maximum Metal allocation is in bytes. Timings and exact predictions can vary by library and hardware. `report.py` expects these four manifests. It independently checks every saved flag, summarizes actual choices, forced interference and the five-stage comparisons. The manually designed grammar can inspect the natural language of the request. It has no access to labels at prediction time.

## Optional follow-up

After completing the primary study, run the following for the transfer diagnostic. These branches never become deployable artifacts. Prior jobs and all files in them must remain unchanged.

~~~sh
mkdir "$RUNS/extra"
for seed in 42 73
do
  for name in qwen smol
  do
    model="$QWEN"
    if [ "$name" = smol ]; then model="$SMOL"; fi
    python transfer.py "$model" "$RUNS/$name-$seed" "$seed" "$RUNS/extra/$name-$seed.json"
  done
done
python summarize.py "$RUNS"/extra/*.json > "$RUNS/diagnostic.json"
~~~

This follow-up is specific to MLX and these manifests with an eligible preceding branch. [Protocol, results and limitations](../../docs/UNIFIED50_RESULTS.md).
