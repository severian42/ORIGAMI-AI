# NEXUS 1.5 · Receiver-conditioned intrinsic correction

**Can a model resist picking the first name, even when you only give it one version of a question?** The experimental `ReceiverCorrector` reads two labeled facts, estimates which label the question calls for and can change one internal activation before decoding. The LLM weights stay frozen. A separate, small policy learns from labeled examples and measured model reactions beforehand.

If T compiled an index and V drew the maps, T is the compiler whichever line comes first. If the question asks which person appears first, line order is the answer. The controller sees the question text. There is no field telling it which behavior is right.

[Run a local example](../examples/correction15/README.md) · [Signatures](SYMBOLS.md#receivercorrector-methods) · [Build your own events](DISENTANGLEMENT.md)

~~~python
from origami import ReceiverCorrector

prompt = (
    "T compiled the index.\n"
    "V drew the maps.\n"
    "Who compiled the index? Reply with just the letter.\n"
    "Answer:"
)

# Use the policy made by the example for this exact local checkpoint.
with ReceiverCorrector(model_path, policy="control.json") as reader:
    result = reader.answer(prompt, method="paired")
    print(result["answer"], result["action"], result["continuations"])
~~~

### Choose what the controller may change

| Method | What it observes | Continuations | Risk |
|---|---|---:|---|
| `invalid_forced` | Keep valid output, otherwise choose the higher of the two original first-token scores | 1 | No fitted policy. Conventional format repair only. |
| `native` | Original generation | 1 | Reference |
| `paired` | The prompt, token similarities and six intermediate label gaps | 1 | Can overwrite a correct answer. Pairing happens during calibration. |
| `guarded` | Also sees the original generation and checks the alternative | 1–2 | Can still overwrite a correct answer. Agreement is fallible. |
| `validity` (default) | Keeps either valid code. Only retries a malformed answer. | 1–2 | Preserves every originally exact answer **if the correct answer is a visible code**. Cannot fix a wrong valid code. |

All methods see only one layout at inference. A retry reuses the prefix and recomputes the final three layers and the continuation. A preservation decision in `paired` means decode without an edit. It does not require knowing the original answer. `guarded` asks for agreement between the grouped controller and a text-similarity predictor on valid answers. It uses the validity rule on invalid answers. Both retry modes discard an alternative that fails to decode to the predicted code. Neither has a truth oracle. Scores are signed margins, not probabilities.

### When the output contract alone is enough

Use this inexpensive baseline before fitting a controller. It works with an original checkpoint and needs no calibration. An exact tie between code scores resolves to the first line. The output is a constrained selection if `action` is `restrict`. No activation is edited. A valid wrong code stays wrong. If the task allows abstention or a third answer, this constraint is inappropriate.

~~~python
with ReceiverCorrector(model_path) as reader:
    result = reader.answer(prompt, method="invalid_forced")
    print(result["native"], result["answer"], result["action"])
~~~

### Bring your own examples

Use `order_event` with two participant codes, role questions and explicit questions about position. Set `suffix=" Reply with just the letter.\nAnswer:"`. Keep complete tables together. Provide 2–64 distinct teaching events and a separate 2–64 development events. Use different names, contexts and wording for an independent evaluation. Each event has 16 labeled prompts. For an existing verified-format research adapter use `checkpoint=adapter_directory` both when calibrating and when reloading.

~~~python
with ReceiverCorrector(model_path) as reader:
    summary = reader.calibrate(teach, development, save_to="fresh.json", seconds=900)
    print(summary["selection"]["paired"]["pick"])
    # [nominal dose, threshold, fixes, losses, changes considered] on development
~~~

Use a new filename. Saved policies include feature vectors, answer signs and prompt hashes. Handle them as private training data. A checksum detects accidental changes. Only load trusted files. The loader checks the receiver fingerprint. Exact calibration prompts are rejected for in-scope inference. The caller owns semantic split isolation and the correctness of the labels.

### What happens to the model

1. Collect four lexical features, 30 similarity features from embeddings and two intermediate layers, plus six label-score gaps from the evolving residual. Features compare the two lines with the words of this question. The model has three transformer blocks left to run at the decision point.
2. During calibration only, observe actual greedy outputs at signed doses −18, −9, 0, 9 and 18. Give extra weight to prompts where the correct direction fixed an error or the wrong direction broke a correct answer. Fit a regularized kernel predictor of first versus second line. On each eight-view table with target signs `y`, penalize responses in the orthogonal complement `I − yyᵀ/8`. This preserves the desired pattern for that question type. It does not erase all position information. The development split picks the most fixes with zero observed losses, allowing complete abstention.
3. Let `h` be the last prompt residual and `v` be the difference of the two tied output rows multiplied by the final normalization gain. Project away the radial component, `w = v − h(h·v)/(h·h)`. Add `dose × RMS(h) × w/(w·w)`, limited to 12% of the original norm before rounding. Degenerate directions yield zero. This targets a first-order local score gap under ideal RMS normalization. Rounding, the norm epsilon, clipping and the remaining layers can change the result.
4. Complete the normal model computation and greedily decode up to six tokens. A newline or end token must terminate the first line. The trimmed whole line is scored. No matching pair, alternate question, expected answer or future token is supplied. The prefix cache is local to the call.

### Operating limits

This alpha targets local Apple MLX, dense BF16 SmolLM3-3B and Qwen3-1.7B. The two records must each contain one distinct standalone uppercase letter. The question must have the exact suffix above. Each field needs informative English words. The leading-space codes must each tokenize to one token. The prompt limit is 506 tokens. Unsupported record shapes bypass correction into the same short greedy decoder. Invalid model inputs, overlong prompts, mismatched policies and exhausted calibration budgets can raise errors. Use your regular generator for general chat.

The study evaluates all methods from a bank of shared, measured continuations to compare them on identical inputs. Actual single-call behavior is verified separately. Compare against the same cues with plain regression, direct code selection, score adjustment and a rotated intervention before attributing a gain to hidden-state geometry. An answer can improve simply by enforcing the output format.


### What the release experiment found

The primary test reused two frozen NEXUS 1.4 cross-entropy adapters per model. Each received a separate policy fit on 48 labeled events and selected on 24 more. The same 48 held-out cases across 16 role families were repeated for the two seeds. Per line below there were 768 role prompts, 768 position prompts and 384 role-order reversal pairs. A switch counts two different permitted codes on the same role question.

| Receiver | Method | Role right | Position right | Switches | Fixed / lost across both tasks |
|---|---|---:|---:|---:|---:|
| SmolLM3-3B | native | 408 | 365 | 117 | — |
| | paired | 414 | 365 | 115 | 7 / 1 |
| | guarded | 485 | 408 | 133 | 146 / 26 |
| | invalid_forced | 471 | 435 | 181 | 133 / 0 |
| Qwen3-1.7B | native | 536 | 599 | 157 | — |
| | paired | 539 | 603 | 156 | 9 / 2 |
| | guarded | 549 | 609 | 163 | 24 / 1 |
| | invalid_forced | 551 | 612 | 167 | 28 / 0 |

All 297 nonzero single-continuation role edits shifted the final two-code gap in the requested direction. This tests controllability. It does not establish that the selected direction was right. One SmolLM3 policy abstained completely. Neither model passed the required five-point gain, five-point switch reduction and zero-loss test. A missing answer becoming a name can increase switch counts. On the SmolLM3 subset with two valid original answers, guarded reduced switches from 117 to 106, while the formerly incomplete pairs contributed 27 more.

**Transfer warning.** On 96 reformatted WinoGrande validation items with four layouts and two adapter seeds, the one-continuation controller fixed 168 Qwen3 decisions and broke 156. It fixed 31 SmolLM3 decisions and broke 28. Repeated layouts are correlated. This is a stress test, not a leaderboard score. Use the calibrated interventions for investigation. If the only requirement is enforcing a two-code output, test `invalid_forced` first.

### Original checkpoints without the 1.4 adapters

The supplemental test separately calibrated both original models on the same labeled data. Each row has 384 role questions, 384 position questions and 192 reversal pairs. There is one policy per original checkpoint. These are the same questions used above.

| Receiver | Method | Role right | Position right | Switches | Fixed / lost |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B | native | 226 | 163 | 56 | 0 / 0 |
|  | paired | 239 | 172 | 67 | 34 / 12 |
|  | guarded | 265 | 233 | 99 | 135 / 26 |
|  | validity | 264 | 237 | 92 | 112 / 0 |
|  | invalid_forced | 259 | 247 | 85 | 117 / 0 |
| SmolLM3-3B | native | 177 | 91 | 51 | 0 / 0 |
|  | paired | 200 | 94 | 45 | 33 / 7 |
|  | guarded | 251 | 179 | 64 | 168 / 6 |
|  | validity | 246 | 179 | 71 | 157 / 0 |
|  | invalid_forced | 250 | 200 | 90 | 182 / 0 |
