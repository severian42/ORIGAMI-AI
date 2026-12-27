# Reproduce the Evolve 6 experiment

Install this checkout with the Apple extra. Run in this directory. Use a private output directory outside your source tree. Supply the same local checkpoints for training and replay. No network access, generated code execution or real-world actions are required.

~~~sh
OUT=/path/to/new/private-directory
QWEN=/path/to/Qwen2.5-0.5B
SMOL=/path/to/SmolLM2-360M
mkdir -p "$OUT"
for which in qwen smol; do
    model="$QWEN"
    if [ "$which" = smol ]; then model="$SMOL"; fi
    python train.py "$model" "$OUT/$which-forward" --seed 101 > "$OUT/$which-forward.log" || exit 1
    python train.py "$model" "$OUT/$which-reverse" --seed 307 --reverse > "$OUT/$which-reverse.log" || exit 1
done
for order in forward reverse; do
    python replay.py "$QWEN" "$OUT/qwen-$order" || exit 1
    python replay.py "$SMOL" "$OUT/smol-$order" || exit 1
done
python score.py "$OUT"
~~~

Use the same settings for each job. The original study ran both forward jobs before the reverse jobs. Score reads per-run logs and writes summary.json and effects.json. The first three lessons are charged to later learning. The 20 fresh requests per skill share templates across repetitions. Do not tune on this panel. The parser exploits this grammar. Real requests will need a different independent verifier.

For a single learner instead of nine research branches, use `python tasks.py my-job.json` and follow the [developer guide](../../docs/EVOLVE60.md). Use new data for any actual release decision.

## From corrected support tickets to a private job

Run `python corrections.py my-support.json` with only the base package. It builds a small synthetic queue-routing job from historical mistakes, verified corrections and reversed assignments. Read the generated file. The old prediction is separate from the authoritative answer. Each probe varies the owner or an irrelevant note. Start with `origami job inspect my-support.json`, then run `origami job ui my-support.json --model /path/to/local/model --out private-run`. A reviewer should be able to identify which update was rejected and why. This example makes no writes to a ticket system.

For your own records, replace the iterator and the two-code mapping, keep related cases in one split, and collect independent qualification requests. Prefer a deterministic lookup when the source of truth is already structured. A returned answer is a proposal until your application checks it.
