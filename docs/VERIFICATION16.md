# NEXUS 1.6 · Intrinsic relational verification

**The original output is a legal answer. Is it the right one?** In a two-record task a model can choose the wrong person while complying perfectly with the output format. This experimental MLX verifier checks whether the evidence for a different person survives changes to the labels, the ordering and the way the question is asked. The frozen model supplies every measurement. A separate ground truth is still required to measure mistakes.

[Local example and full experiment](../examples/verify16/README.md) · [Signatures](SYMBOLS.md#relationalverifier-methods) · [How hidden edits work](CORRECTION.md)

## Inspection first

Use a local dense, tied BF16 SmolLM3-3B or Qwen3-1.7B model on Apple Silicon. Fit one policy per model using the example, then provide one fresh question. No hidden information about the right answer or the question type is required at inference.

~~~python
from origami import RelationalVerifier

prompt = (
    "A designed the stage lighting.\n"
    "B wrote the dialogue.\n"
    "Who was the playwright? Reply with just the letter.\n"
    "Answer:"
)

with RelationalVerifier(model_path, policy=policy_path) as check:
    result = check.answer(prompt)
    print(result["native"], result["proposed"], result["reason"])
    print(result.get("trace"))
~~~

Inspection leaves the native decision alone. To try a change use `check.answer(prompt, apply=True)` in the same context. That call performs its own measurement. In an application choose inspection or application before each call. `result["action"] == "correct"` means an alternative was committed. Only a separate label tells you whether it was a good correction.

- `proposed` may be the original code, the other code, or `None`. A positive score favors the first record. Scores are signed evidence strengths, not probabilities.
- `reason` distinguishes weak support, a conflict after shortening the facts, a detected contradiction, agreement, an out-of-scope question and a rejected decoding.
- `native` is the original output. `base` optionally includes format repair. `answer` is the returned decision. A valid answer stays untouched unless you explicitly set `apply=True`.
- `probes` counts auxiliary readings, `continuations` counts greedy completions, and `applied_relative` is the actual norm of the accepted residual change divided by the original norm. `attempted_relative` includes rejected edits.
- `method="ridge"` uses a regularized linear receiver trained on the same internal measurements. `method="pooled"` uses thresholded average evidence from the two displays. Both are available for comparison. These still run the full measurement pipeline.

## Teach the rule when to abstain

~~~python
with RelationalVerifier(model_path) as check:
    info = check.calibrate(development_rows, save_to="new-policy.json")
    print(info["rule"])
~~~

Provide 16–1,024 dictionaries with `prompt` and `answer` fields. Each answer must be one of the two visible letters. Use at least eight distinct eligible questions after merging aliases and display reversals, and at least four examples with the correct person in each position. Include hard cases. Keep whole scenarios out of calibration for evaluation. Equivalent questions with conflicting labels are rejected. For a previously trained research adapter, use `checkpoint=adapter_directory` during calibration and serving.

The policy stores tuned thresholds, linear coefficients, fingerprints and hashes of the calibration prompts and views. Keep it private and load trusted files only. Reusing exact calibration views is rejected. Near-duplicates and domain overlap remain the developer’s responsibility. The default calibration timeout is 900 seconds, checked between records. Model loading is separate.

## What the model measures

Imagine changing the name tags on two desks. If the model follows a name tag regardless of who sits there, its answer can look confident while ignoring the evidence. For each incoming prompt, the verifier constructs two readings, one with codes and one with aliases. It systematically swaps labels, reverses lines and substitutes a neutral question. The user provides no paired prompt.

For each reading and layer, let `g(q,o,a)` be the difference in the model’s two option scores. The variables index the question, display order and assignment of names. Form the contrast

~~~text
D(q) = [g(q,0,0) − g(q,0,1) + g(q,1,0) − g(q,1,1)] / 4
R    = D(real question) − D(neutral question)
~~~

Orient the result to the original first record. Any additive score bias independent of assignment cancels in the subtraction. A component reversing with display order also cancels when averaged. Biases that interact with the question and assignment can survive. A sign is evidence of a model response, not a proof of semantic truth.

1. Read the two candidate scores internally with 6, 3, 1 and 0 transformer blocks remaining. For each reading, require agreement between the final contrast and the mean of the last three sampled contrasts. The earliest tap is available to the regression method and the diagnostic trace.
2. Replace the identifiers with one neutral name. Compare the summed log likelihood of the question after each fact. Also measure how much the actual question increases the likelihood of each fact compared with a neutral question. These six teacher-forced sequences contain only text already in the input and fixed framing.
3. The intrinsic score takes the weakest agreeing margin across those six signed measurements. If any disagree, abstain. On calibration prompts require support above the worst wrong direction or one quarter of the median positive margin, whichever is higher, plus a tenth of that median as a buffer. Disable the rule when no support survives. This empirical threshold provides no population safety guarantee.
4. For certain dependent clauses, repeat the test after removing the trailing clause. Require agreement and sufficient support on both. This is a simple English heuristic. If the erased phrase was essential, even agreement can mislead.
5. When an accepted proposal conflicts with the native code, reuse the original prefix, apply the [bounded tangential edit](CORRECTION.md) before the last three blocks and decode again. Only accept a complete response matching the proposal. That last check tests delivery of the intervention. The same network is used throughout, so correlated mistakes are possible.

## Scope and cost

A normal checked answer can require 16 internal variations and six likelihood readings, or up to 44 readings with clause removal. They are batched within the call. The first model completion is always generated. At most one second completion is attempted. This is a **single user prompt with extra inference work**. Each auxiliary sequence has a limit of 128 tokens. No earlier user prompt, KV cache or future word is required.

Use two self-contained English facts, one standalone uppercase letter code per line and the exact instruction shown above. Do not use the verifier with cross-references between records, alias collisions or tasks requiring a third answer. In particular, there must be one uniquely justified code. The default route skips recognized positional questions and option-list or blank-completion syntax. `scope="transfer"` lifts the latter syntax restriction for research. The position guard is a word list. Unsupported shapes follow the same short greedy decoder, with a limit of six output tokens, and are unsuitable for chat. Oversized inputs can raise errors.

By default a malformed answer remains malformed. `restrict_invalid=True` separately enables the conventional first-token restriction from 1.5 for parseable inputs, including inspection calls. That option can change an invalid output even when no internal edit is allowed. Keep it off to measure valid-to-valid repairs. Compare protected cases, changes in both directions and shifted contexts before adopting any rule.


## Measured behavior of this alpha

Each unadapted model received 768 held-out role questions. There were 32 scenarios, each with three framings and eight arrangements. Each model had 480 separate development prompts. The 96 explicit position examples in calibration are routed away from role fitting. The rule never reads evaluation labels. It does see both visible codes and generates internal counterfactual variations.

| Model | Correct before | Wrong valid codes | Invalid outputs | Flagged | Fixed | Lost | Correct after |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM3-3B | 279 | 176 | 313 | 60 | 59 | 0 | 338 |
| Qwen3-1.7B | 363 | 189 | 216 | 34 | 33 | 0 | 396 |

These gains count no malformed-answer repairs. Net accuracy gains over all 768 decisions were 7.68 percentage points on SmolLM3 and 4.30 on Qwen3. The 95% paired intervals over 32 scenario clusters were 5.08 to 10.42 and 2.47 to 6.25 respectively. Qwen3 missed the prespecified five-point target. Neither model committed an edit on 64 ambiguous prompts. The 128 explicit position prompts per model were protected by routing. These observations supply no universal preservation guarantee.

| Role decision rule across the two models | Fixed | Lost |
|---|---:|---:|
| NEXUS 1.5 checked valid-code rule | 69 | 37 |
| Thresholded pooling | 82 | 0 |
| NEXUS 1.6 intrinsic | 92 | 0 |
| Same proposals assigned directly | 94 | 0 |
| Ridge on the relational measurements | 173 | 2 |

In this setting the strongest evidence concerns identifying useful changes. Direct substitution slightly exceeded the hidden intervention, and pooling was competitive. The additional regression uses ORIGAMI measurements. In a secondary analysis, switching its inputs from raw probe measurements to paired coordinates raised repairs from 17 to 56 on Qwen3 and from 63 to 117 on SmolLM3. Losses changed from 2 to 0 and from 0 to 2 respectively. The comparison was introduced after seeing Qwen3’s primary results.

**Transfer failed.** On 160 fresh WinoGrande validation sentences in four arrangements per model, forcing this role verifier onto blank completion fixed five answers and broke two on Qwen3, and fixed two and broke five on SmolLM3. The default scope excludes those prompts by construction. The stronger ridge receiver also regressed on transfer. This is a reformatted stress test, not a leaderboard result. Inspect proposed changes and test your own protected inputs before enabling any edits.
