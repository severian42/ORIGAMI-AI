# NEXUS 1.7 · Adaptive relational verification

**When the model gives an allowed answer, which internal signal would you trust enough to change it?**

One readout follows the strongest letter. Another checks whether the decision changes when only the question changes. A third scores whether each fact makes the actual question more likely. These receivers read the same frozen model. They can all be confidently wrong together.

`AdaptiveVerifier` learns from labeled examples when each receiver has been dependable. It can challenge a decision on one fresh prompt without getting a label, retrieving examples, or modifying weights. It starts in inspection mode. Use it to audit two-record decisions before considering automatic edits. This research feature is separate from adapter training and open-ended text generation.

[Run the example](../examples/adaptive17/README.md) · [API](SYMBOLS.md#adaptiveverifier-methods) · [Fixed verifier](VERIFICATION16.md) · [Hidden edits](CORRECTION.md)

## The smallest useful workflow

Use a local dense tied BF16 SmolLM3-3B or Qwen3-1.7B directory on Apple Silicon with the `apple` extra. Use the checkout containing this alpha. No model weights or fitted policies ship with it.

~~~python
from origami import AdaptiveVerifier

# fit_examples and guard_examples are separate lists of labeled decisions.
with AdaptiveVerifier(model_path) as verifier:
    report = verifier.calibrate(fit_examples, guard_examples, save_to=policy_path)
    print(report["enabled"], report["guard_support"], report["threshold"])

prompt = (
    "A signed off on the design.\n"
    "B drew the floor plan.\n"
    "Who approved the proposal? Reply with just the letter.\n"
    "Answer:"
)
with AdaptiveVerifier(model_path, policy=policy_path) as verifier:
    result = verifier.answer(prompt)
    print(result["native"], result["proposed"], result["reason"])
    print(result.get("readings"))
~~~

For a runnable example with no prepared labels, use `python examples/adaptive17/demo.py "$MODEL" ./my-new-policy.json`. Keep the private output path new. Each record in your own lists has the following shape.

~~~json
{"group":"parcel-17","prompt":"A mailed the parcel.\nB accepted the delivery.\nWho received the package? Reply with just the letter.\nAnswer:","answer":"B"}
~~~

- **Fit** needs at least 16 distinct groups after exclusions. Include both correct answer positions. Supply several kinds of error and verified counterexamples. Every variant of a problem shares one group. Each group has total weight one, regardless of how many prompts you render.
- **Guard** requires at least 12 different groups, both answer positions and eight groups with a correct native answer. This data sets the cutoff. `guard_support` counts groups with useful proposed changes above it. Keep a separate audit split. Don't read the guard result as an independent test.
- **Audit** on unfamiliar groups. Report originally correct answers lost and valid mistakes fixed separately. Include invalids, conflicting interpretations and useful position information. Preserve any rejected alternative and inspect the actual returned string. The [example](../examples/adaptive17/README.md) runs all three stages.
- **Operation** uses the bound policy. An existing checkpoint may be supplied with `checkpoint=` at construction. It must match the policy's receiver. The policy contains small regression coefficients and fingerprints of development views. Treat it as private. Its checksum detects changes, not malicious forgery. Use local trusted files.

## How to read a decision

| Field | What to check |
|---|---|
| `native`, `answer` | The original first line and the returned first line. Both may be `None` if the six-token budget expired. |
| `readings` | Each signed evidence value favors the first record if positive. `trust` is a learned estimate of that channel choosing the right record. A silent channel has no estimate. |
| `channel` | Strongest eligible challenger, which can still fail the threshold. |
| `score`, `threshold` | A penalized score must strictly exceed a checkpoint-specific cutoff. Neither value certifies correctness. |
| `proposed` | Only the opposite code, only if authorized. The default returns the original answer even with a proposal. |
| `reason` | Includes `disabled`, `malformed_native`, `single_source`, `below_threshold`, `review` and `decoder_rejected`. Skips can omit measurement fields. |
| `trace` | Underlying trajectory, order contrasts and both directions of likelihood support. |
| `probes`, `probe_tokens`, `padded_positions`, `continuations` | Per-call work. Prefix and decode counters are separate. Padded positions already include probe tokens. |

For a controlled audit, call `verifier.answer(prompt, apply=True)` **once** instead of inspection. A new call repeats measurement. The engine tries one signed, radius-limited residual change before the final three blocks. The edited continuation must actually decode the proposed letter. On disagreement it returns the original. `action="correct"` means a change was delivered. Only independent evidence establishes whether the change was right. No state is retained between questions.

## What learns

1. Start from [the counterfactual table](VERIFICATION16.md). Readouts use two name systems, order reversal, label reversal and a neutral question. Other probes score a question given each fact and the change in fact likelihood given that question.
2. Build ten signed readings in three families. Activation readings are pooled evidence, question contrast, its trajectory and the strict intrinsic rule. Generative readings score question, conditional and combined likelihood. Matching readings use word overlap, character trigrams and intermediate token similarity. Some readings share measurements. Families are a diversity check and can have correlated errors.
3. Orient the measured features toward the record each channel proposes. For each non-silent channel fit a 38-coefficient weighted logistic regression on whether its proposal was correct. This includes native support, channel agreement, stability under reordering, neutral-question bias and interactions between channel strength and instability. Inputs are bounded. A channel's identity never substitutes for a ground truth label.
4. Require challengers from two families. If `p` is the highest estimated reliability for the other record and `q` the strongest backing for the current record, score `p − max(0, q − 0.65)`. The cutoff is at least 0.80 and at least 0.01 above the largest false challenge on guard. Require two distinct beneficial guard groups above that cutoff or disable all changes. There is no guarantee of zero mistakes under distribution shift.
5. The gate learns **which binary decisions to challenge**. Every challenger suggests the same other code. A switch of winning channel does not establish an ability to synthesize a third answer. Calibration updates only the 380 fitted coefficients and the operating point. There is no automatic update from the model's own guesses.

## Limits and costs

- Exactly two self-contained statements and the four-line format above. Use a single standalone uppercase letter in each statement and no other standalone uppercase letter. Avoid alias collisions, references to codes inside the question and cross-references that change meaning when shuffled. A narrow position filter catches explicit ordinal prompts. Many ambiguous or order-dependent questions can evade syntax checks.
- Shortening a dependent clause can change the task. The controller requires directional agreement on both readings and suppresses unsupported cases. It cannot guarantee the shorter text means the same thing. Overlap checks reject reused probes, including shortened forms, but cannot recognize every paraphrase.
- Limits are 4,096 rows across both development splits, 4,096 characters and 506 input tokens per prompt, 128 tokens per probe, and 900 seconds for calibration by default (at most 3,600). Time and MLX memory are checked between rows. Calibration on thousands of rows can take many minutes. Unsupported or malformed input can be preserved, rejected or returned as an incomplete line. This is a short decision interface.
- Up to 22 extra sequences per prompt, 44 with a shortened reread. The signals all come from the same model. Collecting them is the main expense. The lightweight policy does not imply cheap inference. Benchmark original latency alongside quality. If a simpler rule is adequate, prefer that rule.


## When the model writes “A.” instead of “A”

`AdaptiveVerifier(model_path, restrict_invalid=True)` opts into a two-code fallback for supported inputs. Pass the same argument at calibration and reload. Policies cannot silently switch conventions. Both baseline and intervention keep an exact valid code. For an invalid first line, choose the larger of the two space-prefixed first-token logits, with exact ties going to the first displayed record. This still generates the short line. A punctuation parser would be a different rule.

Check `native` for the raw first line, `base` for the baseline after formatting, `format_repaired` for use of that fallback, `candidate_text` for the raw attempt and `answer` for the final code. In this mode `preserve` refers to `base`. Use the **same rule on both sides** of an audit. Keep the formatting contribution separate from any additional improvement. The option applies only when the two records can be parsed.

## What happened on unfamiliar tasks

A local study used 186 questions with four layouts each from adapted COPA, PAWS and SQuAD data. The source policy learned from roles, Winogrande, sentiment and word sense. It used no target labels. Each entry below counts actual changes on 744 presentations per checkpoint.

| Decision rule | Original correct | Valid errors | Invalid | Fixed | Damaged | Fixed by the older intrinsic rule | Damaged by that rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3, exact first line | 453 | 272 | 19 | 14 | 0 | 43 | 0 |
| SmolLM3, exact first line | 32 | 24 | 688 | 1 | 0 | 0 | 0 |
| Qwen3, optional fallback | 462 | 282 | 0 | 15 | 0 | 44 | 1 |
| SmolLM3, optional fallback | 422 | 322 | 0 | 30 | 0 | 82 | 0 |

The exact-first-line study missed the advance criterion on both checkpoints. SmolLM3 frequently supplied punctuation or continued past the token limit. That motivated the **exploratory** fallback on the same cases. The extra 390 correct SmolLM3 baselines came from the format rule. The adaptive change then added 30 responses across 17 distinct questions. Rotating the edit direction delivered none of the 30. Substituting the proposed code directly delivered all 30. This supports control of delivery without showing a unique benefit over direct selection.

On a separate set of 80 fresh Winogrande questions rendered four ways, source-only adaptive fallback corrected two and broke zero on Qwen3, and changed nothing on SmolLM3. The fixed intrinsic alternative with fallback corrected six and broke four on Qwen3, and corrected five and broke eight on SmolLM3. Additional in-domain development labels changed the picture again. With fallback, repairs on the primary tasks rose from 30 to 45 for SmolLM3 but fell from 15 to eight for Qwen3. The onboarded SmolLM3 policy broke one previously correct Winogrande answer.

Treat the method as a selective research tool. Many correct answers simply never faced a challenge. Related layouts are dependent. These measurements cannot guarantee preservation, overall superiority or transfer to a new task. Keep inspection as the default.
