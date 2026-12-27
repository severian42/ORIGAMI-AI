# Evolve 6.3 · Adaptive Relational Consolidation

A returns desk and a dispatch desk can use the same code to mean opposite things. Can you teach both rules without a task selector, preserve the answers that already work and see why the next decision changed?

`AdaptiveConsolidation` learns a shared two-choice receiver. It compares the direct Dynamic Engram from 6.2 with a rank-eight LoRA branch. It can use either, mix their scores or keep the previous receiver. No prompts are inserted into the incoming request. A learned score changes which of two answers is returned.

[Measured results and failures](EVOLVE63_RESULTS.md) · [Runnable example](../examples/arc63/tickets.py) · [Study instructions](../examples/arc63/README.md)

## Try the full loop

From the matching source tree with a local dense checkpoint and Python 3.12, choose one backend.

~~~sh
python -m pip install '.[apple]'
python examples/arc63/tickets.py /path/to/model private-mlx.json --backend mlx
~~~

~~~sh
python -m pip install '.[hf]'
python examples/arc63/tickets.py /path/to/model private-hf.json --backend hf
~~~

The script teaches both departments, prints new answers and mixture weights, reopens the saved history and rolls back one lesson. Use a fresh output filename. Keep the replay file private.

## Bring your own examples

Provide pairs of opposing requests. The first always expects the first label. The second expects the other label. Give the system an independent checker for both labels. Reserve three separate inputs every time.

| Split | What it can influence |
| --- | --- |
| `pairs` | Training the memory and LoRA, and learning where the new lesson applies |
| `calibrate` | Choosing a checkpoint, comparing branch reliability and setting boundaries |
| `checks` | Comparing proposed decisions and vetoing regressions |

A fourth split stays with you. Run an independent audit on that split after the choices are locked. Protect old and new skills on fresh wording and real exceptions. Keep related accounts or documents together when splitting.

~~~python
from origami import AdaptiveConsolidation

def dispatch(i):
    return (f"Open dispatch case {i}", f"Close dispatch case {i}")

rows = [dispatch(i) for i in range(26)]
# Replace this synthetic ledger with independently checked outcomes.
ledger = {text: y for pair in rows for text, y in zip(pair, "AB")}

def verify(prompt, label):
    return ledger.get(prompt) == label

with AdaptiveConsolidation("/path/to/model", backend="mlx") as engine:
    report = engine.teach(rows[:12], calibrate=rows[12:18],
                          checks=rows[18:], verify=verify)
    print(report["action"], report["checks"])
    print(engine.predict(["Open dispatch case 930"], trace=True))
    engine.save("private-dispatch.json")
~~~

Call `teach` again with new rows to append another lesson. Reuse the same session. The checker must return literal True for the correct label and False for the alternative. Unknown, conflicting or duplicate examples fail before training.

### Read a decision

- `action` in the update report is the chosen strategy for the new proposal. `preserve` leaves serving unchanged. `checks` lists every proposal, the before and after counts and the number of old correct checks it would break. `attempts` records learning rate, steps, warm start, adapter norm and calibration score.
- `branch` in a prediction is the lesson that actually supplied each answer. Zero means the original model. A later accepted update can still defer to an older branch.
- `route` identifies the source. `memory` takes the learned memory's sign. `lora` takes the two native label logits after adaptation. `average`, `global` and `local` mix the scores equally, by one fitted weight or by a request-specific weight.
- `memory_share` is the coefficient on the memory score for each answer, between zero and one. `margin` is a signed score. Positive and exact ties choose the first label. Neither number is a probability.

## Choose the simplest route for your use case

`strategy="adaptive"` is the default. It compares all five strategies and the existing receiver. A deployment can also restrict the engine to one strategy in advance. Choose on independent development evidence.

| Constructor option | Behavior |
| --- | --- |
| `strategy="memory"` | Use the joint memory and selective updates. Skip all LoRA optimizer steps. |
| `strategy="lora"` | Use LoRA for answers. The region test still uses relational features to protect old requests. |
| `strategy="average"` | Mix the normalized answers equally. A strong conventional control. |
| `strategy="global"` | Fit one coefficient from the calibration split. |
| `strategy="local"` | Fit the coefficient and context-dependent correction. |

For a caller who already knows which rule was in force, request a particular retained version. This reads earlier decisions without reverting the active state. It reuses the retained adapter and evidence for a new request.

~~~python
# Inside an open session after two verified lessons
earlier = engine.predict(["Open dispatch case 930"], version=1, trace=True)
current = engine.predict(["Open dispatch case 930"], trace=True)
~~~

Version zero uses the original model. Pinning is an explicit user choice. The automatic experiments never received a version hint. A branch can be recalled only while its history remains available.

## What actually changes

1. **Measure.** The 6.2 joint kernel compares mean and final hidden states, token sequences and character sequences. The fitted memory is external. The MLX backend shares the frozen prefix before the final two layers. PyTorch recomputes the model for adapter trials.
2. **Practice.** Verified teaching pairs accumulate across lessons. Train two rank-eight LoRA trials on the last two blocks' query, value, output, gate and down projections. One starts fresh and the second starts from the previous training candidate when available. Each gets 24 steps by default with fresh optimizer moments. Six checkpoints compete on the calibration pairs. Only the adapters receive gradients.
3. **Measure disagreement.** Normalize each branch by its own 75th percentile absolute calibration score and apply tanh. Let M and L be the resulting scores, d = M − L and y the signed label. The global fit minimizes squared error of L + w d on individuals and pair differences, with a unit penalty toward w = 0.5 and bounds [0,1].
4. **Fit a local correction.** Let K be the calibration kernel. Fit a kernel correction f to the remaining error with squared loss on individual errors and pair differences, plus a 0.72 squared kernel-norm penalty. At inference the memory coefficient is `clip(w + f(query), 0, 1)`. In the correction fit each row's feature is multiplied by its score disagreement d. Exact agreements contribute no direct gradient. A convex mixture cannot fix a shared wrong answer.
5. **Limit interference.** A separate kernel ridge fit distinguishes the current lesson's teaching region from earlier ones. Each strategy competes globally and, after the first lesson, behind an optional region boundary. The two boundaries are zero and the larger of zero or the highest old calibration score for new membership. For a local update, earlier branches handle requests outside the boundary. No task identifier enters at prediction time.
6. **Promote or preserve.** Each candidate must improve individual or complete-pair count on new checks, regress on neither and break no old correct check. Score eligible candidates by correct answers plus twice the complete pairs on new checks, then old checks. Prefer a global replacement on a tie, followed by lower logistic loss. A local update retains earlier branches. A global replacement simplifies serving.
7. **Repeat.** Verified examples and the best training checkpoint survive a deployment veto and can inform a future trial. Serving remains unchanged by that veto. This separation matters when a rule must be withdrawn. Use rollback to remove the last lesson, including its training history.

This is supervised continual decision learning. Memory does not supply LoRA gradients. The controller combines two learned readers of the same model. It does not merge the two into one permanent weight edit. For experiments that inject a residual directly into a transformer block, see [Dynamic Engram](EVOLVE62.md).

## Boundaries and recovery

- Use a supported local, dense, full-attention decoder and two distinct single-token labels. The benchmark uses Qwen2.5-0.5B and SmolLM2-360M with A and B. The suffix is a newline followed by `Decision:`. This interface does not decode arbitrary text.
- Limit each session to eight lessons and each split to 1–24 pairs. Each prompt must fit the context and the 256-token bound, including the suffix. The per-request character cap is 2,048. Use 3–96 steps per trial. The default model weight limit is 4 GB. Cached activations, optimizer state, the index and retained adapters consume additional memory. Serving cost grows with retained routes. Use a single worker per session.
- `save` writes a new file with restricted permissions. It includes raw prompts and their orientations. A digest detects accidental corruption. Only load trusted records. To restore, open an identical fresh session and call `engine.restore(path, verify=verify)`. To undo, call `engine.rollback(verify=verify)`. Both operations reconstruct the retained lessons by retraining, so they cost compute and require the checker for all retained examples. A mismatch of checkpoint choice or promotion stops replay and restores the previous session. This tests choices, not exact numerical identity across hardware.
- A successful gate protects the observed checks only. Independently qualify on unseen examples before use. Existing jobs and the Workbench retain their previous behavior. This is an opt-in Python preview.
