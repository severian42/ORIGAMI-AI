# Reproduce the single-adapter experiment

Install the checkout as described in the [guide](../../docs/ADAPTIVE_CONSOLIDATION.md). Use MLX on Apple Silicon. Start from a private copy of the [progressive course](../progressive/README.md) with `course.json` and the trained `evolve/` ledger. Preserve the original. This protocol expects the approved cart, Python, JSON and SVG skills with SVG as the latest approved native update. Results depend on the original course. A different ledger can trigger a refusal.

Set `MODEL` to the same local checkpoint, `STUDY` to the private copy and `CLINC` to the original CLINC150 `data_full.json`. Run from this example directory.

```bash
set -eu
umask 077
python prepare.py "$STUDY" "$CLINC"
# Include this preparation step for the optional continuation.
python continue_course.py "$STUDY" --prepare "$CLINC"
for policy in relational balanced loss shuffled worst
do
    python study.py "$MODEL" "$STUDY" "$policy"
done
python check.py "$MODEL" "$STUDY"
python score.py "$STUDY" > "$STUDY/primary.json"
# Retrospective only. This has no effect on training or qualification.
python transfer.py "$STUDY"
```

[Freeze the plan](PLAN.md) and retain the data hashes before training. Keep the outside key inaccessible to training and selection. Use a separate owner or process for scoring when independence matters. The scripts keep the key separate by convention. All outputs stay local. Only approved weights may seed another stage. The scorer keeps scores for blocked proposals separate from retained behavior. Use a fresh directory for changed settings. If resuming an interrupted job verify your own code and input hashes first.

For the [continuation](CONTINUATION.md) use the same original ledger. This separate protocol requires the relational first proposal to be rejected and the second to pass directly from the original parent. Freeze the extra split before opening the primary scores.

```bash
python continue_course.py "$STUDY" --run "$MODEL"
python ablate.py "$MODEL" "$STUDY"
python fixed_epoch.py "$MODEL" "$STUDY"
```

The first command reproduces the approved starting adapter and then compares both starting states on a new reminder lesson. The second repeats the second-stage training without the first update for every policy whose first update passed. If the selected epochs differ, the last command compares the fixed final epochs and verifies the adapter IDs. Research-only comparison runs must never replace a rejected candidate. Generation is greedy and one prompt at a time. The full experiment uses hundreds of optimizer updates and thousands of decodes. Plan for private storage of prompts, labels, answers, receipts and adapters.

[Recorded results and limitations](../../docs/CONSOLIDATION_RESULTS.md) · [Use the library with your own data](../../docs/ADAPTIVE_CONSOLIDATION.md)
