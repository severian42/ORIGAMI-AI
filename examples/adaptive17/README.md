# Try adaptive verification

The demo fits a small, private policy for a local model, reloads it and audits changes on separate questions. It never writes the model. Installation uses this checkout and Apple Silicon.

~~~bash
python -m pip install -e '.[apple]'
python examples/adaptive17/demo.py "$MODEL" ./new-policy.json
~~~

`MODEL` is the local dense BF16 SmolLM3-3B or Qwen3-1.7B directory. The example uses 72 fit prompts, 56 guard prompts and 24 separate audit questions about who did what. These fixtures are for integration testing. A disabled policy can be a correct result. Check the counts of valid errors, correct originals, false flags, repairs, damage and rejected attempts before trying a new domain.

## Bring your own decisions

Make three local JSONL files. One object per line, with exactly one correct visible code. A record looks like this.

~~~json
{"group":"invoice-42","prompt":"A issued the receipt.\nB sent the payment.\nWho paid the invoice? Reply with just the letter.\nAnswer:","answer":"B"}
~~~

Keep alternative wordings, reversals and label permutations of a problem in the same file and group. Use real labels supplied by a separate source. Keep both correct answer positions represented. Include at least 16 fit groups, 12 guard groups with at least eight groups containing correct original answers, and an independent test. Use more groups when possible. Output may include private group IDs and answers.

~~~bash
python examples/adaptive17/demo.py "$MODEL" ./another-policy.json \
  --splits fit.jsonl guard.jsonl audit.jsonl
~~~

Once you have a policy, [the API guide](../../docs/ADAPTIVE17.md) shows how to check a new decision in memory. The default is inspection. Keep the model's answer if no challenger has support.

## Reproduce the research workflow

The other scripts are for a local research archive, separate from the demo. They require the previous [1.6 study](../verify16/README.md), two dense checkpoints and your own datasets. Keep source data, policies and outputs private. Use trusted files. No dataset download or credentials are required by these scripts.

- Use `panels17.py --help` with local directories for the run, 1.6 and 1.5 records, followed by the path of a local `eval.json` list of SST-2 items with `key`, `text`, `choices` and `correct` (a sibling `train.json` holds COPA training items with `question`), a directory containing `wic-train.parquet`, `paws-{train,validation}.parquet` and `wino-validation.parquet`, then a COPA validation parquet, SQuAD 2.0 `dev-v2.0.json` with its sibling `train-v2.0.json` and both model paths. Run this command for `extra`, `pilot` and `test`. PyArrow and tokenizers are needed for preparation. Checksums and selected IDs are written with the panels. Exact membership depends on the inputs and row order.
- `observe17.py RUN PREVIOUS KEY MODEL extra` acquires a local development bank. Use `qwen` and `smol` for KEY. `PREVIOUS` is the private 1.6 run directory. Run `learn17.py RUN PREVIOUS KEY --lock` for both checkpoints. Then repeat observation with `pilot` and run `learn17.py RUN PREVIOUS KEY --pilot --lock` for the separately labeled condition. The offline study reuses verified earlier measurements instead of recomputing them in the public fitting API.
- Freeze hashes of the code, inputs, fitted policies and plan before running `observe17.py RUN PREVIOUS KEY MODEL test`. Run checkpoints in sequence. Put an empty `STOP` file in RUN to interrupt between samples. The acquisition bank computes all intervention branches, including rotations and bypassed cases, for the matched audit. It shares only identical probe measurements. The live API operates on one input in isolation.
- Execute `score17.py RUN` once both measurement banks are complete, then `check17.py RUN` with Python assertions enabled for a separate standard-library reconstruction. Run `live17.py RUN KEY MODEL` to compare the installed model against offline decisions on a sample. Files are immutable by convention. Choose a new directory for another study.

These transformations create short paired tests. Report them separately from official dataset or leaderboard scores.

After scoring, run `explore.py RUN` to create a self-contained, private `Inspect.html`. It embeds all question texts and model responses. Keep it out of published artifacts.


For an optional, explicitly separate format comparison, pass `--restrict-invalid` to the demo with a fresh policy path. The audit will count fallback uses and score both sides under the same format rule. To reproduce that exploratory comparison in the archive, run `formats.py RUN PREVIOUS fit` and then `formats.py RUN PREVIOUS audit`, followed by `replay_codes.py RUN KEY` for each key. The inspector expects both the strict and optional code reports. Generate it last.
