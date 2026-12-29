# Adaptive Consolidation Windows

A good version of your model can appear between two checkpoints. Evolve can **hold onto it without interrupting the rest of training**. Once per epoch, it tests one nominated version. At the end, a single winner faces independent checks, and a failed check blocks export.

[Qwen3-4B results](WINDOWS103_RESULTS.md) · [Reproduce the experiment](../examples/windows103/README.md) · [Controller source](../src/origami/unified/windows.py)

## What this looks like in a real run

<picture>
  <source media="(max-width: 620px)" srcset="art/window-trace-mobile.svg">
  <img src="art/window-trace.svg" width="100%" alt="Seed 1031, first epoch. Weakest reminder token was at 99 percent at step nine while an old token was at 37 percent. The controller saved step 11. The eventual candidate failed transfer.">
</picture>

At step 9 the model was confident about both reminder commands in the next batch. It struggled with a previously learned skill in that same batch. At step 11 both groups looked better together. Evolve copied that adapter, finished the epoch at step 12, evaluated the copy and resumed from 12. The copy won development selection and scored 41/42 on the later audit. **It still failed the separate transfer check.** Without that check the headline number would have concealed a regression on a to-do request.

Each point measures a different batch. The vertical axis is the lowest probability assigned to an expected token when the correct earlier tokens are provided. The curve is a training signal. Only unaided generation on fresh requests can establish whether the skill survived.

## Use it

Install one backend in a fresh environment.

~~~bash
python -m pip install 'origami-local[apple]==11.3.0'  # Apple Silicon
# python -m pip install 'origami-local[hf]==11.3.0'   # PyTorch
~~~

For a new project, first [train a course](UNIFIED.md) and [export a verified shared adapter](ADAPTIVE_CONSOLIDATION.md). A shared adapter is one LoRA checkpoint serving every skill. Keep its manifest digest separately. Reopen the same completed course, provide every earlier skill and at least one new skill, and keep the checker version unchanged. The base weights stay frozen.

~~~python
from pathlib import Path
from origami.unified import ConsolidationWindows

def add_skill(model, run, parent, panels, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    result = run.consolidate(
        **panels,
        parent=parent,  # (directory, manifest_sha256)
        windows=ConsolidationWindows(),
        replay_pairs=4,
        epochs=3,
        max_updates=128,
        seconds=1800,
    )
    result.write_report(output / "decision.html")
    print("Candidate step", result.selected_step)
    for row in result.window_history():
        print(row["epoch"], row["step"], row["end"], row["reason"], row["lost"])
    if not result.passed:
        print("Previous version retained", result.report["reasons"])
        return parent
    target = output / "approved"
    return target, result.save_verified(target)

def predict(model, approved, prompts):
    path, sha256 = approved
    with model.open_shared(path, sha256=sha256) as ask:
        return ask(prompts)
~~~

Supply these entries in the `panels` dictionary.

- `teach` and `development` with adjacent opposing examples for each skill, for example “What reminders are scheduled?” and “Move tomorrow’s reminder to Friday.” Supply verified answer strings. The application owns any actual execution.
- `audit` with new opposing pairs. Never use audit failures to retry a different checkpoint on the same examples.
- `transfer` with new groups of four. Use answer A, answer B, then the same A and B expressed differently. Keep the answer order aligned.
- `protected` with separate named controls the base already handles correctly, including the original protection families.
- Optionally `checkers` and `version` matching the parent, or `observe` for an additional unlabeled test panel after selection.

See [panel requirements](HOMEOSTASIS102.md#what-goes-in-panels) and [complete study code](../examples/windows103/study.py). The splits must be disjoint. Prompt checks do not discover every paraphrase or shared scenario. Keep the data and raw reports private. Review a separate application panel before putting approved weights into service.

## Which API should I use?

| Goal | Call or setting |
| --- | --- |
| Use repeated verified answers without updating weights | `run.remember(...)` |
| Let development results choose whether training is needed | `run.homeostasis(..., strategy="auto", windows=ConsolidationWindows())` |
| Test the timing rule on a shared adapter without external memory | `run.consolidate(..., windows=ConsolidationWindows())` |
| Try capturing states during private block repairs | `run.homeostasis(..., config=Homeostasis(mode="recovery"), windows=ConsolidationWindows())` |
| Keep the original schedule without snapshot tracking | Omit `windows` |
| Compare using the same instrumentation | Set `mode="epoch"` or `mode="loss"` in `ConsolidationWindows` |

Both settings classes are in `origami.unified`. Windows require `initialization="inherit"`, `policy="relational"` and a verified parent. They are disabled by default. In automatic mode the engine may skip training entirely. Then `selected_step` is `None` and `window_history()` is empty. Check `memory_passed` separately. Approval for an adapter never authorizes attaching an untested memory.

## How the selection works

1. **Match the reading to the right weights.** The loss computed during update 12 was produced by the state after update 11. Snapshot that state before applying the update. Exclude the epoch's starting state. Store the current and best interior candidates in memory, without writing a checkpoint per batch.
2. **Test both directions.** Group the current pairs into existing and new skills. For each group take the minimum correct-token probability, computed as `exp(-maximum token cross-entropy)`. At the answer fork, `contrast - abs(bias)` is the weaker of the two signed gaps. Its sigmoid gives support against the opposing answer. The adaptive candidate must clear 0.5 on all three readings.
3. **Prefer sustained support.** Over the last `history` readings, default 3, maximize the weakest joint reading. Break ties by current support, then mean support and finally the earliest step. Only the current reading must clear the threshold. A short or unstable epoch can fall back to its endpoint. History resets each epoch. A full-vocabulary token probability is already bounded above by the corresponding two-token probability. The fork check helps explain the decision, but does not demonstrate additional predictive information beyond the worst-token minimum.
4. **Reuse existing checks.** When Homeostasis already probed a repaired state at this step, a loss of an earlier positive development margin disqualifies it. An eligible probed state takes priority over unprobed training signals. Among those states, prefer more positive margins on new or previously weak cases, then less erosion and better margin utility. These probes cost extra in Homeostasis. The plain window comparison uses none.
5. **Spend one development check.** Generate answers with the nominated weights, verify the norm and restore the epoch endpoint before proceeding. The optimizer keeps its original trajectory. Across epochs, prefer fewer lost answers, then the strongest weakest skill, then the highest average. Only one development winner goes to audit.
6. **Qualify before export.** Apply the [existing independent gates](HOMEOSTASIS102.md#read-the-decision). Check earlier, named and protected answers, complete pairs and reworded families, then serialize and reload. A rejection keeps the parent. There is no automatic deployment or second chance on the audit.

`mode="loss"` selects the lowest mean per-example training cross-entropy over the interior states. `mode="epoch"` always selects the endpoint. All modes perform the same number of scheduled development checks. Snapshot copies, hashing and different generated lengths can change latency. Count those costs before comparing with other trainers.

### Inspect a decision

`result.window_history()` returns aggregate rows with epoch, nominated optimizer step, resume step, reason, development counts and selection flag. `result.selected_step` describes a candidate even if the audit rejected it. `result.write_report(path)` includes the trajectory and gate outcomes without prompt or answer text.

The private trace records state identifiers and the measurements used for each nomination. Use [offline replay](../src/origami/unified/qualification.py) with the original labeled panels, validators and an independently stored report digest. Replay recomputes the selection from recorded signals. It cannot prove a supplied label is true or guarantee that an unmeasured capability survived.
