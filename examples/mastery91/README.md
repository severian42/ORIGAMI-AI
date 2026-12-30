# A local assistant for conflicting preferences

Can a model follow the current choice when the previous choice is written last? This assistant drafts an enabled or disabled recommendation. It never modifies settings, sends messages or updates a model during use. The caller selects a setting. Training and testing use artificial records.

## Try one model

Open the root of the [11.5.0 source archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.5.0.zip) for the scripts. Use Python 3.12 and a supported local checkpoint. Set `MODEL` to that directory. This example uses MLX. Use `origami-local[hf]==11.5.0` and `--backend hf` for PyTorch.

```bash
python -m pip install 'origami-local[apple]==11.5.0'
LAB=$(mktemp -d)
EX=examples/mastery91
python "$EX/study.py" "$MODEL" "$LAB/run" --backend mlx --history mastery > "$LAB/run.log"
origami runtime status --run "$LAB/run"
python "$EX/assistant.py" "$MODEL" "$LAB/run" --skill backups --request 'Old: disable. Current: enable.'
python "$EX/assistant.py" "$MODEL" "$LAB/run" --skill backups --challenge enable disable
python "$EX/assistant.py" "$MODEL" "$LAB/run"
```

Only active routes can answer. An unavailable setting or unexpected answer yields `defer`. A challenge uses the two opposite actions **you** specify, with the positive action first. It reports all twelve requests, reference answers, outputs and failed checks. A failed challenge or deferred one-shot request exits 2. Try `/check receipts send skip` in the interactive session. Use a blank line to exit. Human confirmation is still required. Never tune a study using its final audit.

## Reproduce the full study

Set `QWEN` and `SMOL` to local Qwen2.5-0.5B and SmolLM2-360M checkpoint directories. Use a new private directory with room for all courses. The following Bash script finishes all training before running a single external audit. Logs and model artifacts stay private.

```bash
set -eu
umask 077
LAB=$(mktemp -d)
echo "$LAB"
EX=examples/mastery91
mkdir "$LAB/streams" "$LAB/audits"
for phase in study audit; do
  for order in f r; do
    flags=()
    modes=(mastery weights foundation reset)
    if [[ "$order" == r ]]; then
      flags=(--reverse)
      modes=(foundation weights mastery)
    fi
    for mode in "${modes[@]}"; do
      for family in qwen smol; do
        model="$QWEN"
        if [[ "$family" == smol ]]; then model="$SMOL"; fi
        key="$family-$order-$mode"
        run="$LAB/streams/$key"
        if [[ "$phase" == study ]]; then
          python -u "$EX/study.py" "$model" "$run" --backend mlx --history "$mode" "${flags[@]}" > "$run.log"
        else
          python "$EX/audit.py" "$model" "$run" "$LAB/audits/$key.json" --backend mlx --history "$mode" "${flags[@]}"
        fi
      done
    done
  done
done
python "$EX/results.py" "$LAB" "$LAB/summary"
origami runtime compare "$LAB/summary/mastery.json" "$LAB/summary/foundation.json" --require-emphasis
```

The last command returns 2 when the evidence is insufficient. Read `summary/results.json` for the full comparison, rejected lessons, order effects, forced interference, acquisition and costs. This example requires complete streams and unchanged bypass responses. The final audit runs once per skill from a cold start and checks switching in reverse order. Hold out additional tasks if you change the policy after inspecting results.

[How the checks work](../../docs/MASTERY91.md) · [Original study](../../docs/MASTERY91_RESULTS.md)

## What if only the newest adapter is available?

After the final audit, run an optional interference test on any arm. Use `--reverse` for reverse courses.

```bash
python "$EX/carrier.py" "$QWEN" "$LAB/streams/qwen-f-mastery" "$LAB/last.json" --backend mlx --history mastery
```

For each earlier approved skill, this switches from its own route to the latest approved native adapter and back. The JSON records which previously correct answers broke, how many improved and how many complete families were lost. The earlier route must reproduce its original answers after restoration. This diagnostic does not retrain or promote anything.
