# Evolve 6.3 · comparison on a local Mac

[API and algorithm](../../docs/EVOLVE63.md) · [Findings and limitations](../../docs/EVOLVE63_RESULTS.md)

Use an idle Apple silicon host, Python 3.12 and fresh private output directories. The training comparison uses MLX. The ticket example also works with Hugging Face and PyTorch.

~~~sh
python -m pip install '.[apple]' pyarrow
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=examples/arc63
P=/path/to/private/experiment
Q=/path/to/Qwen2.5-0.5B
L=/path/to/SmolLM2-360M
mkdir -p "$P/runs"
python "$S/tickets.py" "$Q" "$P/replay.json" --backend mlx
~~~

## Prepare the input

Supply local, labeled parquet files with their original row order. The intent IDs assume the original dataset label ordering. Keep the source digests in the generated folder. No training examples, user-specific paths, model weights or raw external predictions ship with this directory.

| Argument | Files and fields |
| --- | --- |
| BANKING77 | One train and one test parquet matching `train*.parquet` and `test*.parquet`, with text and label. The first label is activate_my_card. |
| CLINC150 | Same file patterns, with text and intent. Use the ordering starting with restaurant_reviews and nutrition_info. |
| Language | `paws-train.parquet`, `wic-train.parquet`, `wino-train.parquet` and corresponding `-validation.parquet` files. PAWS uses sentence1, sentence2 and label. WiC adds word. WinoGrande uses sentence, option1, option2 and answer (1 or 2). |
| RTE | `rte-train.parquet` and `rte-validation.parquet` with premise, hypothesis and label. |

~~~sh
python "$S/data.py" /path/to/banking /path/to/clinc /path/to/language /path/to/rte "$P/data"
~~~

Data preparation creates 24 binary lessons with 12 teaching pairs, six calibration pairs, eight check pairs and 20 external pairs each. Four lessons use generated role changes with different test wording. The other lessons sample existing datasets. This is a controlled transfer study with an A/B response contract. It does not reproduce leaderboard settings.

## Fit, lock and replay

~~~sh
set -e
for seed in 631 947; do
  python "$S/run.py" "$Q" "$P/data" "$P/runs/qwen-$seed" --seed "$seed"
  python "$S/run.py" "$L" "$P/data" "$P/runs/smol-$seed" --seed "$seed"
done

for seed in 631 947; do
  python "$S/score.py" "$P/data" "$P/runs" --cell "qwen-$seed" --model "$Q"
  python "$S/score.py" "$P/data" "$P/runs" --cell "smol-$seed" --model "$L"
done
python "$S/score.py" "$P/data" "$P/runs" > "$P/summary.json"
~~~

`run.py` opens only the teaching file. Every controlled policy uses the same full pool of expert computations. The two standalone methods train independently. The five-second adaptation ceiling is device dependent. A timeout invalidates the run. Choose a different declared budget before testing if your device requires it, and keep that experiment separate. `score.py` checks the four ledgers, replays branch selection and vetoes, shuffles external inputs and compares deployed predictions with the public API. The input separation is procedural. Store all files in a trusted private location.

In the summary, `table.all.final` counts fully correct pairs after all lessons, `lost` counts previously correct answers that ever fail after later lessons, and `end` counts those still wrong at the end. `raw` bypasses the protection gate on the immediate lesson for attribution only. `adaptive_plain` removes local retention of older branches. `shuffled` permutes the relation between calibration examples and learned corrections. The repeated exposures are linked. Interpret the intervals using the six parent sequences.

## Optional independent execution check

Run a single policy at a time through the public API, with its own clock and fresh models. This uses the same labels as the study. It compares the answers with the saved shared execution, then rereads each first lesson using the original version after the fourth lesson. A disagreement stops the check. These are reproducibility checks on the same data.

~~~sh
for policy in memory lora adaptive; do
  python "$S/verify.py" "$P/data" "$P/runs" "$Q" "$L" "$policy"
done
~~~

For a second count from saved raw scores, the following command needs only the Python standard library. It checks the accuracy, acquisition and loss counts, then reports the first regression by update type and diagnostic rankings by task.

~~~sh
python "$S/recount.py" "$P/runs" "$P/summary.json"
~~~
