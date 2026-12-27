# Predictive learning inheritance | paired counterfactual study

[User workflow](../../docs/EVOLVE61.md) · [Evidence](../../docs/EVOLVE61_RESULTS.md)

This research harness isolates the decision about training. It intentionally fits every alternative to observe what would have happened. A normal continual job runs just the selected main branch.

## Reproduce locally

Use the source checkout and Python 3.12. The original runs used a local M4 Max, the MLX backend, Qwen2.5-0.5B and SmolLM2-360M. Provide the standard local BANKING77 parquet files with integer labels in the original order, one `train*.parquet` and one `test*.parquet`. The preparation step needs PyArrow. The model runner does not. Use an empty private directory outside your checkout. Keep the generated data, teacher outputs, checkpoints and per-request scores there.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1
umask 077
ROOT=/path/to/empty/private-folder
QWEN=/path/to/local/Qwen2.5-0.5B
SMOL=/path/to/local/SmolLM2-360M
S=examples/inheritance61
mkdir -p "$ROOT/runs"
python "$S/data.py" /path/to/parquet "$ROOT/data"
python "$S/study.py" "$QWEN" "$ROOT/sanity" "$ROOT/data" --control
~~~

Run serially on an idle machine. Keep normal Python assertions enabled. Inspect the synthetic open/close control before the main run. It should show nonzero updates, good development performance for a familiar mapping, and a successful snapshot round trip.

~~~sh
set -e
for seed in 113 287; do
  python "$S/study.py" "$QWEN" "$ROOT/runs/qwen-$seed" "$ROOT/data" --seed "$seed"
  python "$S/study.py" "$SMOL" "$ROOT/runs/smol-$seed" "$ROOT/data" --seed "$seed"
done

# Only after all decisions and training curves are fixed
for seed in 113 287; do
  python "$S/score.py" score "$QWEN" "$ROOT/runs/qwen-$seed" "$ROOT/data" --seed "$seed"
  python "$S/score.py" score "$SMOL" "$ROOT/runs/smol-$seed" "$ROOT/data" --seed "$seed"
done
python "$S/score.py" summary "$ROOT/runs" "$ROOT/data" > "$ROOT/summary.json"
~~~

Each cell has a 2,700 second safety limit and 3,616 optimizer updates. The script never executes a model response. The final pass checks model identity, input digests, choices, budget, pair isolation and round promotions. It reloads distinct selected checkpoints and grades exact generated answers. The summary can be recounted offline without running either model. Timings and the checkpoints fitting inside the three-second limit can vary by machine.

## Interpretation

`clock` estimates a shared adaptation deadline from observed checkpoint times. `updates` imposes only the update limit. `horizon` measures whether the pilots picked the best outcome at the same 30-step main training horizon. Only that last view gives a like-for-like ranking of the four starts. `rotate` reassigns forecasts among siblings with a common parent as a diagnostic. It requires predictions from other targets and is unavailable to an online learner. `sft_extra` has privileged access to every practice label. Frozen methods incur acquisition and prediction costs under `inference`. Check the scope and uncertainty in the results before interpreting any comparison.

### Optional follow-up

The follow-up was designed after seeing the main outcome. It splits the cost of choosing the correct letter from emitting a valid answer, then scores any missing checkpoints needed to measure an unattainable best assignment after trial costs. It writes a separate diagnostic file. It never changes the locked assignments.

~~~sh
python "$S/diagnose.py" "$ROOT/runs" "$ROOT/data" --qwen "$QWEN" --smol "$SMOL"
# Recount later without a model
python "$S/diagnose.py" "$ROOT/runs" "$ROOT/data"
~~~
