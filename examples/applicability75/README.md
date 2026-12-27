# Does the saved choice apply today?

Train a small controller on paired responses. It gets a raw message, measures the model twice, and decides whether to read a learned default. The examples use fictional shipping orders and local files.

[How it works](../../docs/EVOLVE75.md) · [Measured results](../../docs/EVOLVE75_RESULTS.md)

## Try one model

Install this checkout with `python -m pip install '.[apple]'` on Apple Silicon or `python -m pip install '.[hf]'` for PyTorch. Supply a dense local Qwen2.5-0.5B or SmolLM2-360M base. Run from the repository root.

~~~sh
umask 077
export HF_HUB_OFFLINE=1
MODEL=/path/to/model
BE=mlx   # or hf
E=examples/applicability75
python "$E/demo.py" "$MODEL" --backend "$BE"
~~~

The demo learns from 159 examples, tests 44 development messages, prints the chosen actions and demonstrates a current-order evidence callback. With no saved preference, the router can follow an explicit choice and will need help with an ordinary default. To exercise all paths, use the [7.4 demo](../internalize74/README.md) to create an approved preference skill on the same model and backend. Supply the matching digest and a customer from that course.

~~~sh
python "$E/demo.py" "$MODEL" --backend "$BE" --skill "$RUN/preference.safetensors" --digest "$DIGEST" --name Marcus
~~~

If an update is rejected, there may be no file. An active preference can also fail to clear the two-question check. An investigation is then expected. Use `lesson.py` to see the exact supervision. `demo.py` includes the local lookup and independent order confirmation. These are example fixtures. Replace the authorization and outcome sources with real application policy.

## Reproduce the blind study

First produce the separate 7.4 cold room and grading panel following its full stress-test instructions. Let `PRIOR` point at that run's root. Use a fresh output directory for every model/backend.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUN=$(mktemp -d)
python "$E/panel.py" "$RUN/hold"
python "$E/prepare.py" "$RUN/hold/requests.json" "$PRIOR/study/cold" "$RUN/blind"
python "$E/teach.py" "$MODEL" "$BE" "$RUN/controller"
python -I "$E/blind.py" "$MODEL" "$BE" "$RUN/controller" "$RUN/blind"
python "$E/replay.py" "$MODEL" "$BE" "$RUN/controller" "$RUN/blind"
python "$E/score.py" "$RUN/controller" "$RUN/hold" "$PRIOR/panel"
~~~

The reader directory contains the raw messages, exchange terms, renderings, customer names, numeric preference skills and digests. It contains no scoring key. The earlier optional unrelated panel is omitted if the previous run didn't include it. The separate replay process reuses the same measurement path to compare classifier families. It checks its paired predictions against the reloaded controller before scoring.

For the second round, use the separate 7.4 MLX confirmation courses. Let `FRESH` be the output directory of `examples/internalize74/confirm.py` for this model. Only after scoring round one, promote its 120 messages to a feedback set.

~~~sh
python "$E/followup.py" "$MODEL" "$RUN/controller" "$FRESH/room"
python "$E/check_round.py" "$RUN/controller" "$FRESH"
~~~

The 80 messages in the second round are fixed independently of the three strategies. Labels are in the example source for reproducibility. They are used for scoring only. The script calls the public decision interface and never asks an outside human to complete predictions. It retains experimental data locally. Do not deploy from an example manifest.
