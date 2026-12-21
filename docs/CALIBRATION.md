# Guided intervention calibration

Included in `origami-local` 1.2.0. Run `python -m pip install --upgrade origami-local` in your environment and restart `origami ui`. Choose **Calibrate** to try the included recordings. [Use a local model](START.md#use-a-pretrained-model) · [Try the Python example](../README.md#should-i-use-this-edit)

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
4. Add standalone protected prompts, then a new case. This case is the only prompt opted into a live decision. Set optional review limits under **Search settings**. Run once. Inspect the practice results, guard changes and confirmation before using the decision.
5. Use **View Python** for a reusable session. **Export JSON** contains your text, scores, settings and model profile. Keep it private. For bulk entry choose **Paste a task or reuse an export → Show current task**, edit the JSON and select **Replace form**. Importing a report reuses inputs only. It cannot load a model, grant edit permission or restore a previous approval.

The Workbench keeps a loaded model until unload or a switch. Each calibration run starts the search again. Reusing confirmation data for tuning turns it into development data. Use new confirmation cases and a third, untouched sample before deployment.

## Python contract

`origami.discover_models()` checks the Hugging Face cache and LM Studio model directory. Pass a folder to inspect that location instead. A result includes `path`, `backends`, `installed`, `family` and `weight_bytes`. The matching CLI is `origami model discover`. CLI paths are private. The browser receives checkpoint names and opaque selection IDs.

| Argument to `model.calibrate` | Contract |
|---|---|
| `pairs` | 1–16 before/after prompt pairs in Python, up to six in the browser |
| `checks`, `confirm` | Each has 2–8 (prompt, expected completion) rows and both labels |
| `protected` | 1–8 standalone prompts to stress-test and bypass during prediction |
| `choices` | Two exact strings, default `(" Yes", " No")` |
| `strengths` | One to four positive magnitudes through 0.8, default 0.1, 0.25 and 0.5 |
| `max_js` | Maximum protected divergence in bits, default 0.02 |

The full calibration input has a 16,384-token budget plus the session context limits. Use `origami.from_pretrained` in a context manager. The resulting guide belongs to that live session. Its JSON report is evidence, not an executable plan.

## How the selection works

1. Learn the normalized mean change between paired, normalized last-position activations at the three measured depths. Trial vectors are scaled relative to the activation norm. Base weights stay frozen.
2. Score the same practice prompts without an edit and with both signs of each strength at every measured layer. The decision is between the two supplied tokens. A tie has no choice. Require a fix, zero lost correct choices, no protected top-token flips and no protected drift above the limit.
3. Prefer more fixes. Break ties by smaller magnitude, earlier layer and positive direction. Repeat the winner, then check all unedited practice and protected logits for exact restoration. Without a winner, skip confirmation.
4. Run that one setting on confirmation and the same guards. Require the same improvement and protection rules, repeat the edit and replay the clean logits. There is no second attempt on confirmation. A failed eligibility check preserves the model. An inconsistent replay invalidates the session and raises an error.
5. Inspect `guide.report["diagnostics"]`. A simple comparison fits a cutoff on the original first-minus-second logit using only practice labels. It tries zero, the constant decisions and midpoints between observed gaps. Ties in accuracy favor the smallest absolute cutoff and then the smaller cutoff. The first choice wins strictly above the cutoff. This diagnostic does not select edits. A passing intervention need not outperform that alternative.

For two choices with logits z₁ and z₂, the gap is z₁ − z₂. The first conditional probability is 1 / (1 + exp(−gap)). Full probabilities use all vocabulary logits. `model.score_choices(prompt, choices)` costs one prefill. Inspect `choice`, `top`, `margin`, and each candidate’s `probability` and `conditional`. Neither number estimates the probability that the real-world claim is true.

## Serving a decision

~~~python
# Inside the same model session, after calibration
result = guide.predict(prompt, allow_edit=in_scope, min_margin=0.2, min_mass=0.1)
if result["action"] == "review":
    print("Check the evidence before deciding")
else:
    print(result["action"], repr(result["answer"]))
~~~

Set `in_scope` yourself. The default is false. A protected token sequence always bypasses editing. A preserved prediction reads the original model once. An approved in-scope edit reads clean, edited, edited and clean scores. Exact replay checks cover next-token logits. They cannot guarantee unrelated behavior on untested prompts.

The optional gates above are examples. A tie, insufficient absolute gap or insufficient total probability for the two candidates returns no answer. Even a high-confidence model can guess on missing evidence. These gates cannot independently establish whether the question is answerable. Supply your own evidence check.

For costs inspect `guide.report["work"]`, the per-decision `reads` and cumulative `model.work`. For P pairs, T trials, D practice rows, C confirmation rows and G protected prompts, a selected trial costs 2P + (T + 3)(D + G) + 4(C + G) prefills before serving. Without a winner the cost is 2P + (T + 2)(D + G). Model loading and token lengths matter too. The UI includes the new case in its work total.
