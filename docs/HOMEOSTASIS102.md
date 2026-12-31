# Evolve 10.2 · Relational Homeostasis

To test an intermediate state before it disappears, pass [`windows=ConsolidationWindows()`](WINDOWS103.md) to `run.homeostasis`. Fast memory and weight approval remain separate.

**Can my assistant learn to change a reminder without breaking the commands it already knows?** Take a verified shared adapter. Give it examples of looking up and updating reminders. Evolve can try a fast memory, train a new version of the shared adapter in isolation and check each result separately. Turn off the memory to find out what the weights actually learned.

Included in 10.3. Install with `python -m pip install 'origami-local[apple]==11.6.0'` for MLX or `python -m pip install 'origami-local[hf]==11.6.0'` for Hugging Face with PyTorch. Start with a [completed course](UNIFIED.md) and [verified shared adapter](ADAPTIVE_CONSOLIDATION.md). The course needs at least one approved native skill. The feature is opt-in.

[Qwen3-4B results](HOMEOSTASIS102_RESULTS.md) · [Reproduce the comparison](../examples/homeostasis102/README.md) · [Controller source](../src/origami/unified/homeostasis.py)

## Choose the behavior you want

| Developer goal | Call | What can qualify |
| --- | --- | --- |
| Use reliable repeated answers now without gradient updates | `run.remember(...)` | Fast memory attached to this parent |
| Avoid training if development answers already suffice | `run.homeostasis(..., strategy="auto")` | Preserve the parent, use fast memory, or attempt training |
| Find out whether the adapter itself can learn | `run.homeostasis(...)` | Separate decisions for a shared successor and the original parent with memory |

A fast memory is a private record of your verified examples. A successor is a fixed-rank LoRA adapter used on every request, with no memory, task tag or router at serving time. Neither changes the pretrained checkpoint or the live course. A blocked successor can coexist with a useful memory. Each must earn its own export.

## Add a lesson to your application

Here is one pair for the new skill. Put several independent pairs in each panel. The application owns the labels and the action checker. Do not execute generated calls.

```python
reminder_pair = [
    {"prompt": "What reminders do I have today?", "answer": "reminder.show()"},
    {"prompt": "Move the dentist reminder to Friday.", "answer": "reminder.update()"},
]
```

Supply a parent directory and the digest returned by its `save_verified` call. Keep that digest independently. Retain the same model, backend, course, protection groups and checker version. The code below takes a completed run and application data. The [example scripts](../examples/homeostasis102/) build complete panels and run a real continuation.

```python
from pathlib import Path
from origami.unified import Homeostasis

def learn(model, run, parent, panels, destination, questions):
    out = Path(destination)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = run.homeostasis(
        **panels,
        parent=parent,
        strategy="auto",
        config=Homeostasis(),
        replay_pairs=4,
        epochs=3,
        max_updates=128,
        seconds=1800,
    )
    result.write_report(out / "review.html")
    if result.action == "consolidate":
        path = out / "shared"
        digest = result.save_verified(path)
        session = model.open_shared(path, sha256=digest)
    elif result.action == "memory":
        path = out / "private-memory.json"
        digest = result.save_engram(path)
        session = model.open_engram(path, sha256=digest, parent=parent)
    else:
        path, digest = parent
        session = model.open_shared(path, sha256=digest)
    with session as answer:
        return result.action, path, digest, answer(questions)
```

This function uses the default exact checker. If your parent used custom validators, include the same `checkers` map and `version` in `panels`. Use an independent confirmation set before enabling any real action. Treat the saved memory, private reports, prompts and adapter files as sensitive. An artifact plus a digest from the same untrusted directory cannot authenticate itself.

### What goes in `panels`?

Each named split is a dictionary of skill names to lists of prompt and answer dictionaries. Cover every earlier and new skill. Supply 2–12 skills in total. The two rows of each pair must be adjacent and require distinguishable answers. A custom checker accepts `(expected, actual)` and must return a Python Boolean. Give each pair a distinct optional `pair` ID shared by its two members. Keep whole scenarios apart across splits.

| Key | Purpose |
| --- | --- |
| `teach` | Trusted examples, supplemented by complete verified practice pairs from active skills. No production answer becomes a label on its own. |
| `development` | Memory threshold, strategy, preservation probes, repairs and checkpoint selection. |
| `audit` | Independent opposing pairs used once for the final decision on each path. |
| `transfer` | New families of four rows in order A, B, reworded A, reworded B. Repeat the same two expected answers in the same order. |
| `protected` | Separately named control groups including all earlier protection families. Exact-match answers. Include fresh positive examples the base gets right. |
| `observe` | Optional lists of strings without answers, up to 256 per skill. Recorded after the decisions. |

The engine checks overlap by normalized prompt, token sequence and available group IDs. It cannot detect every semantic duplicate. Supply genuinely different cases. Keep post-decision labels inaccessible to training. When you add another skill, use fresh evaluations even if the previous proposal was rejected. A rejection leaves no new parent to track those prompts for you.

## What the controller does

1. **Store.** The [sequence memory](../src/origami/unified/sequence_memory.py) reuses Dynamic Engram's joint kernel. It combines pooled and final frozen states with token and character patterns. It fits a multiclass ridge readout over verified strings. At most 256 complete training pairs fit in this implementation, including replay. It rebuilds from the verified bank for a new parent.
2. **Decide.** Suggestions require a supported target, sufficient local similarity and a repeated answer. Choose a threshold on development data that gains answers with zero losses. Abstain if none works. Automatic mode leaves a perfect parent alone, defers training if the calibrated memory achieves perfect development answers, and otherwise trains. A subsequent audit veto ends the attempt.
3. **Rehearse.** Each step includes one pair per skill. Weak decision-token contrasts and difficult answer suffixes receive greater weight. Jointly holding out a pair's labels estimates neighborhood support. The full controller increases weight on weakly supported old pairs, supported new pairs and skills losing their margin. This changes gradient mass without silently adding more examples.
4. **Protect relationships.** The training loss adds a hinge at the first token where the opposing answers diverge. For earlier examples the target floor comes from the parent's weakest correct-token margin, scaled by `reserve` and clipped to [0, 2]. A nonpositive floor is inactive. This preserves some decision evidence while leaving other coordinates free to change.
5. **Forecast.** Every `interval` proposals and at epoch end, measure the worst correct-token margin under a correct prefix. At the halfway point in adapter-factor space, extrapolate the endpoint as `2 * halfway - start`. Measure the actual provisional endpoint separately. Log sign mistakes on previously positive old examples. The optimizer has already produced a private proposal. Nothing has reached the serving model.
6. **Anchor.** [Relational DeltaAnchor](../src/origami/unified/delta.py) compares effective updates `2 BA`, so a change of LoRA coordinates alone need not trigger drift. Blend the proposal with the verified parent and project back to the original rank using two thin QR factorizations and a small SVD. Discard a projection that increases distance. A predicted loss or safety-margin erosion doubles the anchor fraction, capped at one. This geometric check alone cannot certify the answers.
7. **Repair.** A forecast or anchored margin below the protection reserve triggers trials restoring one block at a time from the segment start. Test up to four final adapted blocks by default. Rank by lost old signs, margin erosion, newly positive signs and remaining margin utility. Reset optimizer state after rollback or block replacement. The strict controller may stop learning if every segment is reversed.
8. **Verify.** Choose one epoch on development data. Generate the audit, control and transfer answers with memory detached. Check the frozen parent with memory separately. Never promote the combination of new weights and old memory on the strength of either individual result. Qualified weights must round-trip through serialization and repeat their answers.

### Read the decision

- `result.passed` authorizes only the shared adapter. Require zero measured prior and named-answer losses, sufficient complete audit pairs per skill, a complete-pair improvement, protected base and parent answers, and a complete transfer family improvement per new skill. If all skills are old, at least one must improve on transfer.
- `result.memory_passed` authorizes only the fast memory with the original parent. It must pass the corresponding checks on the same independent panels. `result.action` prefers qualified weights, then qualified memory, otherwise the original parent. No deployment is automatic.
- `result.report["homeostasis"]` contains the configuration, support estimates, decisions and private probes. `report["total_work"]` includes diagnostic and observation work. `result.write_report(path)` writes an aggregate HTML review. Skill names and failure categories remain visible.
- To replay an audit offline call `origami.unified.qualification.verify_decisions(result.report, **labeled_panels, sha256=result.sha256)`. Omit `observe` and pass the original validators. The Boolean return is the adapter verdict. A memory-only run returns false even when its memory is qualified. Inconsistent evidence raises. Keep the trusted digest separately. Replay checks the recorded arithmetic and decision rules. Cold inference checks the actual exported behavior.

### Modes and limitations

`Homeostasis()` uses `mode="full"`, `interval=4`, `rate=0.15`, `reserve=0.6`, `strength=0.08` and `max_blocks=4`. Diagnostic configurations include `anchor`, `predict`, `engram` and `no_memory`. The latter drops memory guidance from the full controller. The others add the named component to relational rehearsal. The predictive control can revert an entire segment. The research mode `recovery` delays complete rollback until the epoch boundary and ranks new signs ahead of cushion erosion after minimizing old sign losses. It uses the same final checks.

Training and cold generation can be expensive. The wall limit is checked between bounded operations. An in-flight kernel or model load can exceed it. A timeout never authorizes an export. The fast readout can return supported multi-token answers and abstain to the parent. It cannot invent unseen strings. Neither a short panel nor a small weight delta excludes forgetting elsewhere. Test on your own independent cases before trusting a new version.
