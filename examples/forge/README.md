# Forge · a local assistant for Git attributes

Forge drafts a single `.gitattributes` line. You choose the attribute and supply one simple filename and the request. The model infers whether to set or unset the attribute. A deterministic formatter renders the line. No commands come from the model. Your project stays untouched.

## First request

Use the [source install](../../README.md#train-your-first-adapter) with Git, Python 3.12 and a local Qwen2.5-0.5B or SmolLM2-360M checkpoint. Run from the source root.

```bash
export MODEL=/path/to/local/checkpoint
export RUN="$HOME/.origami/forge-first"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" inspect
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" teach
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" verify
origami runtime dashboard --run "$RUN" --out "$RUN/decisions.html"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" chat
```

The default keeps skills isolated between lessons. Use `--history both` before `teach` only to investigate combined inheritance in a new directory. [See the measured downside](../../docs/RUNTIME_RESULTS.md).

In chat type `/skills`, then try a supported skill. Exit with `/quit`. You can also request one draft.

```bash
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" ask diff notes.md "show the patch"
python examples/forge/assistant.py --model "$MODEL" --run "$RUN" ask diff notes.md "hide the patch" --expect unset
```

- **Ordinary use** returns a draft or defers. The app checks the proposed state using a cached Git fixture. It cannot tell whether the proposal matches your intent.
- **Checked review** uses `--expect` as an independent statement of intent. A known mismatch allows at most one repair. This mode requires the original default course and an active skill. It is excluded from the study scores.
- **Scope** includes `text`, `diff`, `merge`, `export-ignore`, `export-subst` and three `linguist-*` attributes. The assistant supports literal basenames without spaces. It does not parse a repository, handle competing patterns or predict the behavior of GitHub Linguist. Git checks an isolated attribute assignment on a fixed filename and a separate unaffected file. Human authors supply the target states.
- **Failures** are normal. A missing route cannot produce a draft. Inspect the dashboard for qualification failures or harm. Raising a threshold after looking at an evaluation changes the experiment.

## Reproduce the 16 courses

Set `QWEN` and `SMOL` to the two checkpoint directories. Set `LAB` to a new, private directory on a machine with Apple MLX. Allow room for 128 training records and approved artifacts. Set `--backend hf` consistently for a separate PyTorch replication. The bundled study uses MLX.

```bash
set -eu
mkdir -p "$LAB/streams" "$LAB/audits"
for order in f r; do
  flags="--seed 41"
  arms="reset both weights experience"
  if [ "$order" = r ]; then
    flags="--reverse --seed 173"
    arms="experience weights both reset"
  fi
  for history in $arms; do
    for family in qwen smol; do
      model="$QWEN"
      if [ "$family" = smol ]; then model="$SMOL"; fi
      run="$LAB/streams/$family-$order-$history"
      python examples/forge/study.py "$model" "$run" --backend mlx --history "$history" $flags > "$run.log"
    done
  done
done
```

Run the loops under Bash, where the unquoted controlled flag and arm lists split into arguments. Keep the last line of each log. Use an empty output directory for a new study. For a dry run add `--inspect` to a single invocation. The `--pilot` switch selects the separate reviewed attribute.

Only after every training decision is fixed, reopen the models in new processes. The audit includes reverse switching and protected base replay.

```bash
set -eu
for family in qwen smol; do
  model="$QWEN"
  if [ "$family" = smol ]; then model="$SMOL"; fi
  for order in f r; do
    flag=""
    if [ "$order" = r ]; then flag="--reverse"; fi
    for history in reset weights experience both; do
      key="$family-$order-$history"
      python examples/forge/audit.py "$model" "$LAB/streams/$key" "$LAB/audits/$key.json" --backend mlx $flag
    done
  done
done
python examples/forge/results.py "$LAB/streams" "$LAB/audits" "$LAB/summary.json"
```

`results.py` needs the core library and Git. It verifies decisions, re-grades external states and checks the update budget. See [study design and findings](../../docs/RUNTIME_RESULTS.md). Only the forward seed-41 study uses the same course fingerprint as `assistant.py verify`. For a different course use `runtime.verify(lesson(seed, reverse))`.
