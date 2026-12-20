# Relational Acceptance Testing

**Change a fact. Shuffle the labels. See which one matters.** Use a short decision with 2–4 distinct options. Set the answer key and required changes before running anything. ORIGAMI sends only the question and rotated options to the model.

~~~sh
origami accept init switches.json
origami accept run /path/to/checkpoint switches.json --out run.json --html run.html
origami accept check switches.json run.json --html rechecked.html
~~~

Use a new path each time. Open the private HTML locally. Filter to lost drafts, stable errors or protected cases and compare each order. The base install can create contracts and re-score saved JSON without weights. Live runs need a compatible [local model](START.md). Use `--backend hf` or `--backend mlx` if necessary. Use `--backend hf --device cpu` to force CPU execution for supported HF models.

~~~python
import origami

suite = origami.AcceptanceSuite(
    choices=["East", "West"],
    cases=[
        dict(id="a", question="Live in East. West move planned. Live region?", expected="East"),
        dict(id="b", question="Live in East. West move completed. Live region?", expected="West"),
        dict(id="c", question="Live in East. West move planned. Ticket renamed. Live region?", expected="East"),
        dict(id="d", question="Only West is live. Live region?", expected="West", protected=True),
        dict(id="e", question="Both reports are missing. Live region?", expected=None),
    ],
    pairs=[["change", "a", "b"], ["preserve", "a", "c"]],
)
suite.save("regions.json")
with origami.autonomous("/path/to/checkpoint") as bot:
    report = suite.run(bot)
report.save("regions-run.json")
report.visualize("regions.html")
print(report.inspect()["changes"])
assert suite.verify("regions-run.json").passed
~~~

The assertion deliberately fails on any unmet requirement. `None` in Python or `null` in JSON requires an actual abstention. The current controller abstains on a near tie. It has no general uncertainty detector. An option named “Unknown” is an ordinary answer.

## The contract

- Use a single shared choice list, 2–256 unique questions and 1–512 distinct pairs. IDs and options are exact and case sensitive when referenced. Each pair names two concrete expected answers. Standalone controls and abstentions count toward the overall result.
- A change requires different answers. Preservation requires the same answer. Each side must also match its key in every cyclic start. Two equally wrong answers can satisfy preservation alone. A protected case must be correct at every start, even if its draft was wrong. Protected harms count lost correct drafts separately.
- Each start runs the complete reflection again, including calibration, optional edit, restoration and any review. These are cyclic shifts, a subset of all permutations for three or four choices. Three options cost three decisions, typically 24–30 prefills per case. Rotations and overlapping pairs are correlated.
- All answers and all pairs must pass. Exit 0 means success, 1 means failed requirements with a completed report, 2 means an invalid or incomplete check. Treat either nonzero exit as a closed gate. Preserve the original contract separately. Rechecking verifies coverage, order, trace arithmetic, counts and the derived summary. A consistently fabricated trace can pass. Use [full evidence](AUDITING.md) for a mechanical claim. Keep both files private.
- The report measures decision time separately from setup. It cannot prove timing, prompt token counts, the model identity or behavioral generalization. For a deployment test, hold out new events, log setup and compare your best existing rule. The [starter reference](../examples/portable/switch_rule.py) solves the exact starter grammar without a model.

## Read the differences

| Compare | What it isolates within a decision |
|---|---|
| First read → mean | Average centered label scores, aligned by option, across orders |
| Mean → calibrated | Subtract 0.35 times the blank-question mean |
| First read → edited alone | Native response with the temporary intervention on that prompt |
| Calibrated → controller | Add the bounded contribution from that response |
| Controller → returned | Accept or veto a proposed revision using the same checkpoint |

A skipped edit has no edited-only observation. The available denominator excludes it. Abstention credit requires the returned action. Tied raw labels use the first displayed maximum. `inspect()["order_disagreements"]` counts other raw order winners differing from the first. The acceptance report separately measures sensitivity of the final decision.

### Two failures of intuition

A small retrospective Qwen2.5-0.5B CPU dispatch exercise used Denver, Boston and Austin. Only a completed receipt changes location. These selected examples illustrate interpretation. They carry no accuracy guarantee.

| Event | Draft | Mean | Calibrated | Controller | Returned | Correct |
|---|---|---|---|---|---|---|
| Austin received, Boston pending, Austin listed first | Boston | Austin | Austin | Austin | Austin | Austin |
| Denver received, then Boston received, Austin only planned | Denver | Denver | Denver | Denver | Denver | Boston |

The first correction was already available from averaging. In the second case, all three starts returned Denver. Stable answers and correct answers are different properties. A last-received rule solves the rigid grammar. Test natural exceptions separately.
