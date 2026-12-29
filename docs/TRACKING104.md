# Relational Capability Tracking

An assistant can get the same number of calendar requests right after training while silently trading a correct lookup for a correct edit. **Follow each answer through training.** Evolve 10.4 tests the same requests at many checkpoints and retains one candidate per epoch for actual generation. The selected candidate still faces a separate audit.

[Qwen3-4B study](TRACKING104_RESULTS.md) · [Study protocol](../examples/tracking104/PLAN.md) · [Implementation](../src/origami/unified/tracking.py) · [Original missed window](WINDOWS103_RESULTS.md#the-window-both-selectors-missed)

**Deployment caution.** In the [Qwen3-4B study](TRACKING104_RESULTS.md) the tracker agreed with most generated development answers but missed all nine observed losses, each on the same repeated JSON case. The three internally qualified adapters broke earlier answers on the outside panel. Keep the previous adapter available. Independently check your own application before serving an update.

## Use a completed course

Install `python -m pip install 'origami-local[apple]==11.3.0'` or `python -m pip install 'origami-local[hf]==11.3.0'`. Start with a [completed course](UNIFIED.md) and a [verified shared adapter](ADAPTIVE_CONSOLIDATION.md). The parent is a directory and its separately stored manifest digest. A private course stays on its original backend.

~~~python
from origami.unified import CapabilityTracking

def teach_next(run, parent, panels, report_file):
    result = run.consolidate(
        **panels,
        parent=parent,
        policy="relational",
        initialization="inherit",
        windows=CapabilityTracking(max_examples=4096),
        epochs=3,
        max_updates=128,
        seconds=1800,
    )
    result.write_report(report_file)
    print("Probe costs", result.capability_work())
    for row in result.capability_history():
        if row["nominated"]:
            print(row["step"], row["old_lost"], row["weakest_new"])
    print("Final candidate", result.selected_step)
    return result
~~~

Use the [shared panel format](HOMEOSTASIS102.md#what-goes-in-panels) with every old skill and at least one new one. Include `teach`, `development`, `audit`, `transfer` and `protected`. Supply the parent's checker version and trusted checkers if applicable. Require distinct scenarios across splits. Use identifiers for each opposing pair when available, with distinct IDs for the two presentations. Prompt deduplication alone cannot detect every repeated scenario.

**Development and transfer have an additional structure.** Put A, B, A again, B again in adjacent groups of four. The last two examples must express the same decisions differently. Each checker must accept both same-side answers and reject the opposite one. Here is a single illustrative family.

~~~python
calendar = [
    {"prompt": "What is on Friday?", "answer": "calendar.show()"},
    {"prompt": "Move the meeting to Friday.", "answer": "calendar.update()"},
    {"prompt": "Read back Friday’s agenda.", "answer": "calendar.show()"},
    {"prompt": "Reschedule that meeting for Friday.", "answer": "calendar.update()"},
]
~~~

Keep the labels out of the prompt. Use actual generation and an application checker for semantic equivalence. The tracker itself measures one expected token sequence. An equally valid JSON serialization or paraphrase can receive a poor margin.

## From a reading to a decision

At each candidate step, feed each fixed development prompt with the expected earlier answer tokens. At every position compare the expected token’s logit with the largest competing logit. The smallest gap across that answer is its margin. A strict positive margin means every expected token won under those prefixes and that batch shape. Ties count as misses. Backend rounding, stop handling and alternate valid answers can all make this differ from generation.

1. **Protect.** Count each old answer whose positive parent margin became nonpositive. A newly correct answer cannot offset that count.
2. **Acquire.** A family succeeds only if both directions in both presentations have positive margins. Prefer the strongest coverage of the weakest new skill. Then prefer more complete families overall and more positive answers.
3. **Resolve ties.** For each previously positive old margin `b`, credit a fraction of its safety margin, capped at one. The fraction is `clip(current / min(2, b), 0, 1)`. Prefer higher mean retention. Next, average `tanh(minimum_family_margin / 2)` within each skill. Prefer the highest minimum across skills, then the highest mean, then the lowest mean development loss. Remaining ties keep the first state.
4. **Generate.** The leading state of each epoch answers the development requests without answer prefixes. Keep the original epoch endpoint for continuation. Across epochs rank first by fewer actual losses, then the weakest skill and the mean paired score. The selector resolves ties, then the earliest nominee wins.
5. **Verify.** Test only the winner on separate audit, transfer and protected panels. No retry on the same audit. Only a passing adapter can be exported. Verify your own held-out application cases and cold reload before deployment.

The input to step two should be trustworthy. If the parent has no positive old margins, there is no margin-based preservation evidence. Inspect the old reference counts, provide better witnesses and check the independent outcomes. A checkpoint that passes a finite panel can still lose an earlier answer elsewhere.

## Costs and controls

The new tracker is optional. The existing epoch schedule and [10.3 training-only windows](WINDOWS103.md) remain available. The tracker uses the same interior states as 10.3. The reading for update 8, for example, belongs to the model after update 7. The final state in each epoch has no next training batch and cannot compete. The first candidate is after update 1. Use at least two updates per epoch.

For a panel with D examples, E epochs and B batches per epoch, the tracker spends **D × (1 + E × (B − 1))** example reads. The default cap is 4,096, with a hard limit of 65,536. A 56-example development panel over three epochs of 12 batches costs 1,904 reads. The forward positions and vocabulary rows reported by `capability_work()` are already included in the corresponding work counters. Forward-only probes and backpropagation have different costs. A learning run can time out even when its update budget fits.

| Selector | What nominates the checkpoint |
| --- | --- |
| `CapabilityTracking()` | Previous-answer losses, new family coverage and margin evidence |
| `CapabilityTracking("validation_loss")` | Lowest mean per-answer development cross-entropy |
| `CapabilityTracking("training_loss")` | Lowest mean next-batch training cross-entropy |
| `CapabilityTracking("accuracy")` | Most positive development answers, then lowest development loss |

All four collect the same measurements for comparison. If you only need rotating training loss without extra probes, use `ConsolidationWindows("loss")`. The latter uses the original first-winner tie rule across epochs. Both new and old approaches support inherited relational training with a verified parent. `run.homeostasis(..., strategy="auto")` may choose memory or preservation instead of training. In that case the history is empty, probe costs are zero, and there is no nominated step.

## What to keep

`result.capability_history()` returns aggregate readings with a step, epoch, selection flags, lost and tracked old counts, positive answers, complete families, weakest new fraction, reserve, support and losses. For nominees only, `generated_correct` and `generated_old_lost` compare the proxy with actual generation. These fields are `None` on other steps. `result.window_history()` describes actual development generations. `result.passed` concerns the independent adapter gate. After a pass, use `digest = result.save_verified(new_directory)` and `with model.open_shared(new_directory, sha256=digest) as ask:` for memory-free inference. Do not overwrite the parent.

Keep the raw report and labels private. Store the digest separately. [Replay](../src/origami/unified/qualification.py) rechecks paired readings, nominations, generation decisions and vetoes from those records. It cannot establish that the source labels were correct or recompute logits without the model.

## Did the probes predict real answers?

After the decision, call `result.capability_calibration(**panels)` with the original teach, development, audit, protected and transfer panels, including any custom checkers and version. Omit unrelated run options such as `observe`. This rechecks the stored decision, works on rejected runs and never changes weights or retries an audit. It compares positive margins with checker-graded generation, counting each distinct nominated adapter once. Each row has a `step` and per-skill counts in `skills`.

- `answer_misses` counts correct generations whose expected answer lacked a strictly positive margin. `alternate_correct` counts the subset with a different accepted string. `answer_false_alarms` counts positive margins followed by a wrong answer.
- `old_lost` counts earlier correct generations that broke. `missed_losses` counts that subset without a margin alert. `false_alerts` counts alerts without an actual regression. `reference_ties` counts old successes with zero parent gap for that nominee.

Repeated nominees and scarce errors can make an overall agreement percentage misleading. Inspect the absolute number of missed losses before relying on the signal. These counts concern the development panel only.
