# Guided intervention calibration

Included in `origami-local` 1.2.1. Run `python -m pip install --upgrade origami-local` in your environment and restart `origami ui`. Choose **Calibrate** to try the included recordings. [Use a local model](START.md#use-a-pretrained-model) · [Try the Python example](FIELD_GUIDE.md#should-i-use-this-edit)

## A case where leaving the model alone is useful

Consider an accessibility listing. A patron wants to know whether the dialogue is visible on the movie screen. A venue can truthfully say “captions available” while requiring a private receiver. Give the model examples of both arrangements and check a fresh contrast before trusting an internal edit.

Open **Calibrate** in `origami ui`. Compare the two Qwen2.5-0.5B recordings. They use different prompts and panels. They are demonstrations selected during development. Neither estimates accuracy on new venues.

| Replay | What to inspect |
|---|---|
| Edit | The practice answers were constant. Layer 18 at +0.1 fixed one answer in practice and another in confirmation. The two protected prompts passed. A simple score cutoff also got both confirmation decisions right. |
| Preserve | Both practice answers started correct. No edit could earn a fix. The confirmation cases stayed unused. |

Look at **Inspect a practice trial**. Open an individual row to see the two probabilities and the input. A high probability for the wrong answer is still an error. **Still wrong** means an error persisted. The guard rows show the original and edited top tokens plus the Jensen–Shannon divergence of the full distributions in bits. A change can exceed the limit without flipping the top token.

## Use your own model

1. Choose **Live · My model** and **Find local models**. Pick a trusted installation. Discovery inspects local layouts and metadata without opening weight tensors. It lists potential matches, estimated file size and whether backend modules are present. Loading performs the full checks. For a checkpoint elsewhere, use `origami ui --model "/path/to/checkpoint" --backend hf` or `--backend mlx`.
2. Set one question containing the literal placeholder `{text}` and two distinct single-token completions. Include leading spaces when the tokenizer needs them. If words split, use labels like `" A"` and `" B"` and describe their meanings in the question.
3. Supply contrasting examples. Keep the subject stable and vary the relation. Put a fresh positive and negative case in **each** of practice and confirmation. Keep closely related cases together when splitting. The library catches duplicate token sequences. It cannot detect paraphrases or label leakage.
4. Add standalone protected prompts, then a new case. The new case and any evaluation batch opt into confirmed edits. Only include in-scope prompts. Set optional review limits under **Search settings** before running. They apply throughout calibration and prediction. Run once. Inspect the practice results, guard changes and confirmation before using the decision.
5. Use **View Python** for a reusable session. A discovered checkpoint uses `origami.resolve_checkpoint(key, backend=...)` on the same machine. The key identifies a location and backend, not a checksum of the weights. Check the profile after loading. If the folder moves, discover it again. Custom folders retain a path placeholder. **Export JSON** contains your text, scores, settings and model profile. Keep it private. Use **Open JSON file** for a local export up to 4 MiB. The browser reads the file locally and only reuses task fields. For bulk entry choose **Paste a task or reuse an export → Show current task**, edit the JSON and select **Replace form**. Importing a report reuses inputs only. It cannot load a model, grant edit permission or restore a previous approval.

The Workbench keeps a loaded model until unload or a switch. Each calibration run starts the search again. Reusing confirmation data for tuning turns it into development data. Use new confirmation cases and a third, untouched sample before deployment.

## Evaluate a batch

In **Live · My model**, expand **Evaluate a batch** and add fresh labeled examples. Alternatively add a `batch` array to your task JSON. For example, with the default choices use `[["Dialogue on the screen.", " Yes"], ["Private headset only.", " No"]]`. Leave the list empty to skip evaluation. Each new run recalibrates. Never tune on the batch or recycle confirmation labels.

~~~python
# Inside the session with a calibrated guide and the README's ask function
report = guide.evaluate([
    (ask("The picture includes subtitles for everyone."), " Yes"),
    (ask("Read captions on a separate receiver."), " No"),
], allow_edit=True)
print(report["original"], report["guided"], report["threshold"])
print(report["lost_to_review"], report["new_errors"], report["work"])
~~~

Use 1–64 distinct cases and at most 16,384 prompt tokens per batch. The input shape in Python is (full prompt, exact expected choice). Workbench inserts the note in the template. Exact token overlap with calibration data is rejected, and the browser also excludes the new probe. Keep paraphrases, previous probes and prior batches separate yourself. Labels are used for scoring only. The batch never changes the chosen setting. Opt in only for in-scope cases. Python defaults to preserving the original.

Each case uses one clean read or four reads for a confirmed edit. The original and the practice cutoff reuse that clean read. The cutoff has no review option, so compare both wrong answers and referrals. The report contains per-case choices, full decision scores, total work and coverage. Expand **Errors by expected answer** or inspect `report["by_label"]` to distinguish false accepts and false refusals. `report["constant"]` flags repeated identical answers or reviews across a multi-case batch. **Save task only** downloads your inputs without scores or checkpoint details. Keep the text private. For example, an edit that increases the raw first-choice gap from 0 to 0.125 leaves the decision under review at a minimum gap of 0.2. It earns no serving gain. Lowering the limit after the fact tests a different policy.

## Python contract

`origami.discover_models()` checks the Hugging Face cache and LM Studio model directory. Pass a folder to inspect that location instead. A result includes `path`, `backends`, `installed`, `family` and `weight_bytes`. The matching CLI is `origami model discover`. CLI paths are private. The browser receives checkpoint names and opaque selection IDs.

| Argument to `model.calibrate` | Contract |
|---|---|
| `pairs` | 1–16 before/after prompt pairs in Python, up to six in the browser |
| `checks`, `confirm` | Each has 2–8 (prompt, expected completion) rows and both labels |
| `protected` | 1–8 standalone prompts to stress-test and bypass during prediction |
| `choices` | Two exact strings, default `(" Yes", " No")` |
| `strengths` | One to four positive magnitudes through 0.8, default 0.1, 0.25 and 0.5 |
| `min_margin`, `min_mass` | Minimum absolute gap and combined full-vocabulary mass. Both default to zero and carry through to prediction. |
| `max_js` | Maximum protected divergence in bits, default 0.02 |

The full calibration input has a 16,384-token budget plus the session context limits. Use `origami.from_pretrained` in a context manager. The resulting guide belongs to that live session. Its JSON report is evidence, not an executable plan.

## How the selection works

1. Learn the normalized mean change between paired, normalized last-position activations at the three measured depths. Trial vectors are scaled relative to the activation norm. Base weights stay frozen.
2. Score the same practice prompts without an edit and with both signs of each strength at every measured layer. The decision is between the two supplied tokens. A tie has no choice. Require a fix, zero lost correct choices, no protected top-token flips and no protected drift above the limit.
3. Apply the configured review limits to both sides. Require an additional correct delivered answer, no loss of a correct delivered answer and no new delivered error. Prefer more additional correct delivered answers. Break ties by smaller magnitude, earlier layer and positive direction. Repeat the winner, then check all unedited practice and protected logits for exact restoration. Without a winner, skip confirmation.
4. Run that one setting on confirmation and the same guards. Require the same improvement and protection rules, repeat the edit and replay the clean logits. There is no second attempt on confirmation. A failed eligibility check preserves the model. An inconsistent replay invalidates the session and raises an error.
5. Inspect `guide.report["diagnostics"]`. A simple comparison fits a cutoff on the original first-minus-second logit using only practice labels. It tries zero, the constant decisions and midpoints between observed gaps. Ties in accuracy favor the smallest absolute cutoff and then the smaller cutoff. The first choice wins strictly above the cutoff. This diagnostic does not select edits. A passing intervention need not outperform that alternative.

For two choices with logits z₁ and z₂, the gap is z₁ − z₂. The first conditional probability is 1 / (1 + exp(−gap)). Full probabilities use all vocabulary logits. `model.score_choices(prompt, choices)` costs one prefill. Inspect `choice`, `top`, `margin`, and each candidate’s `probability` and `conditional`. Neither number estimates the probability that the real-world claim is true.

## Serving a decision

~~~python
# Inside the same model session, after calibration
result = guide.predict(prompt, allow_edit=in_scope)
if result["action"] == "review":
    print("Check the evidence before deciding")
else:
    print(result["action"], repr(result["answer"]))
~~~

Set `in_scope` yourself. The default is false. A protected token sequence always bypasses editing. A preserved prediction reads the original model once. An approved in-scope edit reads clean, edited, edited and clean scores. Exact replay checks cover next-token logits. They cannot guarantee unrelated behavior on untested prompts.

Set limits when calling `model.calibrate`. Explicit limits on `predict` override them for one call and have no validation guarantee. The guide action is `intervene` or `preserve`. A prediction can also return `review`. A preserved answer can still be wrong. A tie, insufficient absolute gap or insufficient total probability for the two candidates returns no answer. Even a high-confidence model can guess on missing evidence. These gates cannot independently establish whether the question is answerable. Supply your own evidence check.

For costs inspect `guide.report["work"]`, the per-decision `reads` and cumulative `model.work`. For P pairs, T trials, D practice rows, C confirmation rows and G protected prompts, a selected trial costs 2P + (T + 3)(D + G) + 4(C + G) prefills before serving. Without a winner the cost is 2P + (T + 2)(D + G). Model loading and token lengths matter too. The UI includes the new case and any batch in its work total. Use LF line breaks for multiline guards. Copy the exact spaces and line breaks to retain protection.
