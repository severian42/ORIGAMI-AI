# Can one adapter keep the old skills while it learns a new one?

**Included in 10.3 · local MLX and Hugging Face decoders.** Imagine an assistant that reads a cart, writes a small Python expression and marks a parcel as shipped. You add calendar editing. An improvement in calendar edits could hide the loss of a previously correct cart answer. Evolve measures both effects on the *same* prompts and can reject the entire proposal.

The original [course](UNIFIED.md) stores approved skills separately. This optional follow-up trains one fixed-rank adapter. Each request uses exactly the same adapter. There is no skill ID, retrieval step or routing model at inference. The base checkpoint stays frozen. The application still owns authorization for every real action.

[What changed on Qwen3-4B](CONSOLIDATION_RESULTS.md) · [Study scripts](../examples/consolidate/README.md)

## Try it on a completed course

Use a private copy of a verified course from this checkout. Install with `python -m pip install 'origami-local[apple]==10.3.0'` or `python -m pip install 'origami-local[hf]==10.3.0'`. You need an active native adapter. A history made entirely of lightweight readers has no starting adapter for consolidation.

Each split maps skill names to adjacent pairs. Here is a single training pair. A real audit needs independent scenarios that correspond to your application.

```python
cart = [
    {"prompt": "What is on the grocery list?", "answer": "cart.show()", "pair": "groceries-01"},
    {"prompt": "Put milk on the grocery list.", "answer": "cart.update()", "pair": "groceries-01"},
]
```

The following function accepts your model, completed run, separate panels and a new output folder. Call it with all active skills and any new ones. The [complete study](../examples/consolidate/README.md) builds a real example from the earlier Qwen course.

```python
from pathlib import Path
import json

def consolidate(model, run, teach, development, audit, protected, out, prompts, parent=None):
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = run.consolidate(
        teach, development, audit=audit, protected=protected,
        parent=parent, initialization="adaptive", replay_pairs=4,
        policy="relational", epochs=3, max_updates=128, seconds=1800,
    )
    result.write_report(out / "review.html")
    (out / "private.json").write_text(json.dumps(result.report, allow_nan=False))
    print("Decision digest", result.sha256)
    if not result.passed:
        print("Keep the previous version", result.report["reasons"])
        return parent
    path = out / "adapter"
    digest = result.save_verified(path)
    with model.open_shared(path, sha256=digest) as answer:
        print(answer(prompts))
    return path, digest
```

Use a list of prompts even for a single request. Keep the returned tuple as the next `parent` and store the digest independently. An unapproved revision cannot be exported. A hard failure such as a timeout or invalid input raises an exception. Neither outcome overwrites the original course or an existing adapter. Reopen the previous trusted bundle to roll back.

## What the inputs mean

- **Teaching** supplies training examples. Optionally set `replay_pairs` from 0 to 32 to add up to that many complete, previously verified practice pairs per active skill, in source order. Evolve rechecks the active ledger and uses the generated attempts. It never fills a missing side with the answer key. A task may omit fresh teaching data only if replay supplies a complete pair. Rehearsal covers the original ledger. Supply the lessons you want retained from later shared revisions again.
- **Development** selects a checkpoint and, optionally, a starting state. **Audit** can only accept or veto the selected checkpoint. Both contain all 2–12 skills, with 1–128 pairs each. Include every earlier skill. Adjacent answers must diverge under both the tokenizer and the checker. Optional `pair` identifiers must match within a pair. Use a unique identifier across tasks and roles.
- **Protected** maps unrelated capability names to lists of prompt/answer records. Single cases are allowed. Supply fresh controls each time and keep every earlier protected name, including registered course protection families. Include the behaviors you want protected. There is no automatic guarantee for omitted tests.
- **Transfer** is an additional optional veto. Supply `transfer=` with four rows per scenario for every skill. Use the same order of correct answers in both phrasings. For a list assistant, that means read, change, paraphrase of read, paraphrase of change. Repeat this block with new scenarios. Omit pair IDs or use a separate ID per opposing pair. An earlier correct answer from either the incumbent or the named skill must survive. Each new task must gain a whole four-answer family. Without a new task, at least one existing task must gain a family. Earlier tasks need some baseline successes to demonstrate retention. This panel can reject a proposed adapter. No rejected alternative gets another attempt on the same panel.
- **Observe** optionally maps the same skill names to lists of unlabeled prompts. These run only after the decision and cannot select a checkpoint. Keep the key separate. Even a rejected candidate can return research predictions. No proposed output is authorization to run a tool.
- **Verification** defaults to exact stripped text. Supply `checkers={"python": same_syntax}` with a nonempty `version` for custom functions taking `(expected, actual)` and returning a boolean. A verifier must accept each reference and reject its opposite. Never execute an untrusted model output. For safety-critical actions use an independent application check as well.

The split checks catch normalized text, matching prompt token sequences and supplied scenario IDs within a stage and across the approved lineage. They cannot recognize every paraphrase or protect against a human reusing an audit from a rejected sibling. Keep an independent split registry when comparing policies. The code assumes a trusted owner, trusted verifiers and a private run directory.

## What changes inside the model

For two opposing answers, find their first divergent token after the common answer prefix. On each prompt measure the correct token's logit minus its competitor's logit. Call the signed margins `a` and `b`. A shared preference for one response favors one prompt and hurts the other.

```text
contrast = (a + b) / 2
bias     = (a - b) / 2
weak     = contrast - abs(bias) = min(a, b)
risk     = max(sigmoid(2 - weak), 1 - exp(-largest token loss in the pair))
weight   = (0.35 + risk) / batch_mean(0.35 + risk)
```

A pair with margins 11 and −1 has the same mean margin as a pair with margins 5 and 5. The weak side distinguishes them. The worst token term also catches broken output formatting and third-token competitors. Evolve detaches these weights and multiplies the mean answer cross-entropy for each pair before the AdamW step. The operation is a reweighting of supervised updates. A change in this score alone cannot demonstrate a new internal representation.

Every update draws one pair per task. Shorter tasks cycle through shuffled pairs. A branch costs `epochs × largest pair count after replay` updates. The default `inherit` starts at the most recent active native adapter or a verified parent. `fresh` starts at the frozen checkpoint with a new adapter. `adaptive` runs both with matched batches, charging both to `max_updates`. Optimizer state is new in all cases. The comparison does not claim equal latency. The time limit is checked between operations, so an active model call may finish after the deadline.

Controls use the same schedule. `balanced` uses uniform weights, `loss` uses mean answer loss, `worst` uses only the largest token loss and `shuffled` rotates relational priorities across the randomly ordered skills. All consume the same examples.

## What earns a pass

1. Select on development data by fewest previously correct answers lost, then the weakest skill, then the average. Each skill score averages individual accuracy and complete-pair accuracy. Prefer the earlier epoch and then inheritance on ties.
2. Audit once. Require no losses against the previous single adapter or the approved named routes on the supplied examples. A previous skill needs at least one correct reference outcome. Require the `min_pairs` fraction for **each** skill, rounded up, and a complete-pair count increase for at least one skill.
3. Preserve previously correct control answers against both the initial model and the incumbent. Every protected group needs a nonempty frozen success. Check the course norm cap. Serialize and reload the candidate and repeat the qualification and control answers before allowing export.

A passing result can still fail on different wording. Audit new scenarios before deployment. The same base and backend are required to open a shared bundle. The manifest contains fingerprints of reserved examples and the history. Treat it as private too.

## Audit a saved decision

```python
from origami.unified.qualification import verify_decisions

passed = verify_decisions(
    report, teach, development, audit=audit, protected=protected,
    sha256=trusted_report_digest,
)
```

Supply the same transfer panel, custom checkers and version when applicable. This recomputes the exposure schedule, numerical priorities, loss, development selection, budget and vetoes from recorded outputs. A valid rejection returns `False`. An inconsistent record raises an exception. The report digest and bundle digest cover different objects. Offline arithmetic cannot independently attest that a checkpoint produced the recorded predictions. Use a fresh model session for that check.

[Study protocol](../examples/consolidate/PLAN.md) · [Continuation](../examples/consolidate/CONTINUATION.md) · [Reproduction](../examples/consolidate/README.md)
