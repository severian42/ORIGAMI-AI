# Evolve 6.7 · Relational Invariant Memory

**Teach a local language model a sequence of two-choice skills and inspect what survives.** One rank-eight adapter carries the learning forward. Each lesson gets a small rehearsal set. Held-out checks decide whether any proposed update may replace the serving weights. At prediction time the decoder uses the current adapter and its original output head. It receives no task selector, examples, saved thresholds or past answers.

[Measured performance](EVOLVE67_RESULTS.md) · [Run the study](../examples/memory67/README.md) · [Three-lesson demo](../examples/memory67/demo.py)

### Try it

From this checkout, use `python -m pip install '.[apple]'` for MLX or `python -m pip install '.[hf]'` for PyTorch. Use a local, supported dense full-attention decoder and two distinct single-token labels, by default A and B. The decision compares these two tokens only.

~~~python
from origami import InvariantMemory

with InvariantMemory("/path/to/model", backend="mlx", lr=0.0015) as model:
    for lesson in course:
        step = model.teach(lesson["pairs"], checks=lesson["checks"],
                           edges=lesson.get("edges", []), verify=verify)
        print(step["action"], step["chosen"], step["replay_pairs"])

    print(model.predict(["My card has not arrived."], trace=True))
    report = model.audit(audit_by_lesson, verify=verify)
    print(report["lessons"], report["any_old_loss"])
    model.save("private-history.json")
~~~

Supply a list of lessons. Each one contains 8–32 teaching pairs and 2–12 separate check pairs. Each tuple holds a request expecting the first label followed by a request expecting the second. The verified examples in a pair should differ in something the receiver needs to act on. Pass `verify(text, label)` returning a Python boolean from an independent record. Each correct label must pass and the alternative must fail. A missing label, duplicate or normalized text or token collision aborts the lesson. Use one session per worker and at most eight lessons. Split related accounts or documents before sampling.

`audit_by_lesson` is a separate list of lists in attempted lesson order. Use 1–256 fresh pairs per lesson with at most 256 pairs total. These prompts are checked for overlap against training and guard records. Keep the audit independent. Selecting a model after inspecting the audit turns it into development data. A tie is an abstention and earns no credit.

### Why did learning stop?

Keep the reports from `teach` in order. Call `model.diagnose(reports)` after each attempt, dropping rolled-back entries. This reads the recorded scores without running the model again.

- `already_correct_on_checks` means all the new checks already passed. Try fresh, harder checks on a separate course.
- `no_new_gain` means no checkpoint improved the total on this lesson.
- `interference` means every checkpoint that improved the new total damaged at least one old check. Inspect `attempts[i]["old_losses"]` in lesson order to locate the conflict. The counts include checks from earlier lessons even when their updates were vetoed.
- `accepted` records a retained proposal. Check `improving_without_guard_loss` separately, especially in ungated controls.

These are diagnostics on the selection checks. Reuse of these checks can bias results. Reserve fresh prompts for the audit.

### Reusing a verified rule

Imagine that loyalty status starts at a particular number of points. A **boundary pair** consists of the last failing and first passing cases. Either one alone can miss a change. Use the [6.6 observer](EVOLVE66.md) to find both, then express them in the language your model receives.

~~~python
from origami import Consequence, ConsequenceVerifier, boundary_pair

axis = Consequence("points", "Eligible.", "Ineligible.")
record = ConsequenceVerifier.capture_boundaries(
    "Silver", [axis], lambda desk, q, n: n >= 9,
    low=0, high=16, budget=5,
)
pair = boundary_pair(record, "points", lambda n: f"Silver account with {n} points. Eligible?")
print(pair)  # eligible at 9, ineligible at 8
~~~

Replace the lambda used for capture with your authoritative service. Pass these pairs among other teaching examples and mark their zero-based positions using `edges`. `boundary_pair` reconstructs and checks the stored capture. The new prompts still require independent verification. The engine cannot establish what arbitrary English text means from the indices alone. The caller supplies a monotone coordinate and direction. Real policies with exceptions or interactions require additional tests.

When no exact boundary is supplied, the engine can select nearby verified opposites automatically. These are candidate distinctions. No continuity or threshold theorem is assumed for natural language.

### What gets learned

1. **Read.** The frozen decoder produces a mean and a final token representation. Normalize each separately, concatenate and divide by √2. A dot product now averages the two cosines. MLX caches frozen prefix states for training the final two blocks. PyTorch uses full forwards.
2. **Remember.** Keep four opposing pairs per lesson by default. Up to half come from marked boundaries, or from greedily matching disjoint nearby opposite-label examples. The remaining slots approximate each class mean by choosing the example closest to the residual needed to bring its selected mean back to the full mean. The loss uses true labels even when a pair is shuffled for a control.
3. **Rehearse.** Use eight pairs per update. From lesson two onward use four new pairs and four from older lessons in rotating quotas. Fresh AdamW moments begin each lesson. The active rank-eight LoRA factors carry forward. Original pretrained parameters stay frozen.
4. **Protect.** Let z be the first-label logit minus the second. For an opposing pair with scores u and v, the weaker correct margin is min(u, −v). This equals (u − v)/2 − |(u + v)/2|. The difference measures separation. The midpoint measures a common bias. Both answers are correct exactly when this margin is positive.
5. **Decide.** At 24 steps the candidates come from updates 1, 2, 4, 8, 16 and 24. Each is compared with the incumbent on the same cumulative checks. It must gain at least one correct new check and lose zero previously correct checks from earlier lessons. Among eligible candidates favor total correct, complete pairs, new correct, then mean clipped signed margin. Keep the earliest exact tie. The new lesson can still lose individual new checks while gaining more than it loses.
6. **Inspect.** `preserve` leaves the serving model unchanged. Even a rejected lesson contributes its checked examples and guard records to later rounds. Teacher scores are measured on the actual retained receiver. `rollback()` removes the latest attempt, its evidence and any accepted update. Version zero is the original model.

The invariant objective uses mean binary cross entropy on the entire batch. On the old rows only it adds 0.1 times mean squared change in the stored logit difference, plus `strength` (default 0.25) times the mean positive shortfall of the weaker paired margin. The target is the old weaker margin clipped to [0.5, 2]. The floor asks for improvement on a previously incorrect or uncertain pair. The ceiling limits pressure to preserve excessive confidence. These are heuristics. They give no guarantee on unseen wording.

### Controls and costs

| Setting | What changes |
| --- | --- |
| `mode="invariant"` | Selected pairs, distillation and the weaker-side loss |
| `mode="boundary_distill"` | Same selection and distillation without the weaker-side loss |
| `mode="boundary"` | Same selection with ordinary supervised loss |
| `mode="relational"` | Weaker-side loss with no distillation |
| `mode="uniform"` or `"full"` | Random pairs or all pairs available for ordinary rehearsal |
| `mode="central"` | Representative examples only |
| `mode="distill", strength=0.1` | Random rehearsal plus squared logit change |
| `mode="shuffle"` or `"random_pair"` | Rotate opposite partners for the penalty, or use random replay with the combined loss |
| `mode="sequential"` | Spend all updates on the current lesson |
| `gate=False` | Experimental control allowing the best tested proposal even with losses |

`slots` ranges from 4 to 16 and cannot exceed the lesson size. Only the full-history strategy retains all teaching pairs for sampling. The selected replay count omits separate guard records, local adapter snapshots, prompt history and cached prefix activations. This is a bounded replay budget. Total training-session memory grows with the course. The report includes logical examples, padded update positions on MLX, guard reads, teacher reads, trial margins, accepted step and elapsed times. Repeated checks are part of selection. They cannot establish out-of-sample retention.

### Two ways to reopen your work

~~~python
# On a trained session that retained an update
model.save_receiver("private-receiver.safetensors")

# In a fresh process, same backend, checkpoint and label order
with InvariantMemory("/path/to/model", backend="mlx") as clean:
    clean.load_receiver("private-receiver.safetensors")
    print(clean.predict(["My card has not arrived."]))
~~~

The weights-only research checkpoint contains no prompt history. Loading it makes that session inference-only. `predict(..., version=0)` still gives the unmodified model. The file is specific to this receiver and does not certify a passing external audit. It is separate from verified skill exports in the generative pipeline.

Use `save` and `restore(path, verify=verify)` with the same model, backend, labels and training settings to resume training. Restore trains again and verifies exact decisions. Numerical differences can cause it to fail. Use new file names, trusted records and private storage. Digests check consistency and do not authenticate an author. Treat adapter parameters as sensitive too.
