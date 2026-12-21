# Inside one small model across seven public tasks

[Open the notebook](../examples/benchmark/Multitask.ipynb) · [Run the dashboard](#reproduce-the-experiment) · [Skip the fine-tunes](#skip-the-fine-tunes) · [Inspect a new answer](#inspect-your-own-example) · [Raw counts and costs](../benchmarks/panel-40.json)

**The most useful finding was how much the choice of readout matters.** On the same sentiment questions, the same trained 360M model got 494 right on its first reading, 649 by averaging both option orders and **729** by reading the change in its hidden state when the options moved. We can measure where the improvement came from and try it without retraining the transformer.

On our primary endpoint, the complete joint system scored **68.99%**. The comparison chosen on development data scored **68.66%**. That is **+0.33 percentage points** with a 95% paired interval of **−2.07 to +2.75**. It failed the predeclared test for a useful overall lead. The comparison used the same menu of ORIGAMI readouts. Standard cross-entropy training combined with that menu reached **69.95%**, the best individual trained checkpoint in this run. Choosing it after seeing the results would change the comparison.

## Seven tasks, three decisions

### 1. Should I update the model weights?

Correct answers on all five language validation sets. Raw is the first presentation on the original 360M base. Each frozen column uses supervised readouts fitted on that model’s activations. The comparison selects between cross-entropy and consistency training by task. Joint adds the geometric training loss. Every learned system selected its readout on development data. Fixes and new errors compare Joint with the selected comparison on the same questions.

| Task | Questions | Raw | Frozen 135M | Frozen 360M | Comparison | Joint | Fixes | New errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 872 | 444 | 682 | 702 | 712 | 729 | 63 | 46 |
| MRPC | 408 | 278 | 273 | 273 | 276 | 278 | 39 | 37 |
| RTE | 277 | 130 | 143 | 150 | 157 | 153 | 26 | 30 |
| CB | 56 | 27 | 36 | 40 | 46 | 42 | 1 | 5 |
| COPA | 100 | 47 | 51 | 64 | 77 | 78 | 9 | 8 |
| **Primary mean** | **First 3 tasks** | **55.33%** | **65.58%** | **67.19%** | **68.66%** | **68.99%** | | |

Relative to the trained readouts on frozen 360M, joint training gained 1.80 points with an interval from −1.48 to +5.08. On CB it lost 4/56 to the selected alternative, a 7.14-point regression. The first three scores each get one vote in the primary mean, regardless of task size. No pooled score combines all seven tasks.

**A cheaper route.** On frozen 360M, the simpler menu achieved 64.40%. Letting the compiler consider contrast readouts raised that to 67.19% (+2.79 points, paired interval +1.95 to +3.63). The same comparison on frozen 135M moved from 63.56% to 65.58%. Both gains came from sentiment in the primary panel. On 360M the selected expanded blend got 702/872 compared with 629 for the simpler blend using the same two readings. It fixed 102 and introduced 29 errors. These are exploratory comparisons on one split. They support testing this feature on another review corpus.

**What contributed?** The comparisons below isolate different changes. Values are changes in primary accuracy measured in percentage points. These secondary analyses share prompts and have no adjustment for multiple comparisons.

| Change | Difference | 95% paired interval |
|---|---:|---:|
| Add joint training and selection to raw 360M | +13.66 | +10.27 to +17.01 |
| Joint system vs selected alternative with only the simpler readouts | +0.78 | −1.87 to +3.39 |
| Add geometric loss to consistency training, both using order mean | +8.48 | +5.22 to +11.86 |
| Replace ordinary cross-entropy with joint training, both using order mean | −2.23 | −4.75 to +0.31 |
| Select a receiver instead of always averaging on the joint model | +3.06 | +2.06 to +4.01 |
| Add the contrast feature to the joint model’s simple blend | +0.72 | −0.64 to +2.07 |
| Send the full blend through a bounded inverse instead of reading it directly | 0.00 | 0.00 to 0.00 |

The consistency-only run selected an early checkpoint and did poorly on sentiment. Joint training recovered much of that loss. It did not beat ordinary cross-entropy under matched averaging. The 3.06-point selection gain came entirely from SST-2. MRPC and RTE both kept the order mean. [Compare every method](../benchmarks/panel-40.json).

### 2. Does the receiver use the relationship?

Try **Answers → Sentiment**, then **Geometry → Sentiment** in the dashboard. Ask the same question twice, swapping Positive and Negative. The last hidden state changes. A contrast receiver learns from how it moves relative to the average of both presentations. An ordinary classifier sees the first state alone.

| 360M checkpoint on SST-2 | Same answer in both orders | Motion along answer direction | First | Mean | First-state ridge | Contrast ridge |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0/872 | 0.0082% | 444 | 488 | 639 | 711 |
| Cross-entropy | 697/872 | 0.4743% | 692 | 702 | 690 | 753 |
| Consistency | 858/872 | 0.3600% | 447 | 444 | 620 | 712 |
| Joint | 170/872 | 2.9421% | 494 | 649 | 680 | 729 |

**Stability can be misleading.** The consistency model gave the same semantic answer on 858 items and scored close to chance. The joint model changed answers much more often. Compared with averaging the very same two readings on the joint model, its selected contrast receiver corrected 129 mistakes and introduced 49, a net **+9.17 points** with a paired interval of **+6.19 to +12.04**. Both methods used the same model calls. Contrast fitting needed labeled training examples. The 753/872 combination above is an interesting retrospective result. Development selection chose a blend for cross-entropy, which got 733.

**Can we put the result back into a representation?** The bounded final-state inverse reproduced the direct full-blend choice on 1,713/1,713 joint-model questions. No request hit the 5% cap. That verifies the algebra and implementation. It confers zero additional accuracy over the same scores read directly.

**Can a live intervention change what the model does?** In a separate 120-question run, temporary edits at an intermediate layer changed 11 decisions, fixing seven and damaging four. Every clean replay restored the original logits exactly. These measurements use a different prompt and should be compared within the live experiment.

| Live path | Correct / 120 |
|---|---:|
| First presentation | 61 |
| Internal edit alone | 64 |
| Same intervention without nuisance removal | 60 |
| Coordinate-shifted control | 63 |
| Average the orders | 74 |
| Calibrate with neutral prompts | 75 |
| Add the measured signal and run self-review | 75 |

The final controller repaired seven mistakes and made six new ones relative to averaging. It tied calibration alone. Diagnostics, control interventions and self-review used 1,434 prompt reads and 104,697 prompt tokens in 38.0 seconds. Influence and restoration are well demonstrated here. A distinct accuracy benefit from the live edit remains uncertain.

### 3. Does it travel to a different model or task?

**One cautionary example for interoperability.** Eight of ten maps passed the response-error gate. Four deliberately mispaired maps also passed. On MRPC both transferred systems selected “Yes” on all 408 questions. Agreement with the teacher was 325/408 and accuracy was 279/408. The gain is reproducible with a constant answer. On SST-2 the smaller transferred model favored one class 871/872 times. A passing score-error test cannot certify useful transfer.

On CB the paired 135M map agreed with the teacher on 48/56 and got 39/56 correct, up from 5/56 with the source’s native order mean. Direct linear regression on the teacher scores got the same 39. If labels are available, compare against fitting the source readout directly, which got 36/56. See **Transfer** for the full class counts, preserved cases and controls. Treat all mapped exports as experimental.

**A promising transfer across subjects.** We trained with two- and three-choice language tasks. ARC asks science questions, usually with four answers. Neither ARC dataset provided labels for training, tuning or selecting a reader. The five model rows within each task all use exactly the same validation items.

| Task and model | First | Order mean | Native A | Learned A | Shuffled | Blend |
|---|---:|---:|---:|---:|---:|---:|
| Easy · frozen 135M | 115 | 160 | 165 | 163 | 142 | 164 |
| Easy · frozen 360M | 148 | 174 | 179 | 183 | 152 | 204 |
| Easy · cross-entropy | 144 | 265 | 274 | 194 | 109 | 237 |
| Easy · consistency | 140 | 204 | 212 | 193 | 130 | 187 |
| Easy · joint | 139 | **292** | **330** | 191 | 87 | 263 |
| Challenge · frozen 135M | 85 | 78 | 78 | 73 | 68 | 75 |
| Challenge · frozen 360M | 82 | 86 | 80 | 97 | 77 | 87 |
| Challenge · cross-entropy | 84 | 91 | 96 | 84 | 73 | 82 |
| Challenge · consistency | 87 | 75 | 90 | 91 | 74 | 96 |
| Challenge · joint | 94 | **93** | **98** | 84 | 75 | 83 |

For the same order-averaged decision, joint training gained **27/570 on ARC-Easy** over cross-entropy. It fixed 53 and damaged 26 (+4.74 points, paired interval +1.75 to +7.72). The ARC-Challenge difference was only **2/299** (+0.67 points, interval −3.34 to +4.68). The learned slot classifier underperformed averaging. Its advantage over shuffled labels alone would be misleading.

For **Native A**, give every answer a turn in position A. Take the score for A minus the average letter score on that presentation. Compare those numbers across presentations. This simple operation uses the model’s own answer rows. It needs all rotations, just like averaging. The joint model reached 57.89% on ARC-Easy versus 48.07% with cross-entropy. We measured this control alongside the other readers. Highlighting the best combination is retrospective. A previously unseen science exam and new seeds would test how well this carries over.

### Does the order of the other options matter?

After seeing the science scores we repeated all ARC questions with the answer list reversed before rotation. This is an exploratory stress test, using the same items twice. Original predictions for the order mean and Native A reproduced exactly. The full table, including B through E when present, is in the [aggregate](../benchmarks/panel-40.json) and **Transfer** view.

| Task and rule | Cross-entropy original → reversed | Joint original → reversed | Joint changed | Joint correct both ways |
|---|---:|---:|---:|---:|
| Easy · mean | 265 → 272 | 292 → 304 | 309/570 | 182/570 |
| Easy · A | 274 → 291 | 330 → 320 | 223/570 | 248/570 |
| Challenge · mean | 91 → 86 | 93 → 90 | 200/299 | 38/299 |
| Challenge · A | 96 → 92 | 98 → 93 | 144/299 | 57/299 |

The difference on Easy with position A fell from +9.82 to +5.09 points. The same model got only 191/570 using position B in the original order. The arrangement of the surrounding answers matters even after balancing their positions. The apparent benefit is specific to the receiver and the easier science set. The replay cost 401,034 tokens per checkpoint across both orders and 88.7 seconds total.

**Practical takeaway.** Start with the frozen compiler when you have examples and a small set of known answers. Compare a learned readout with averaging on fresh questions. For a training budget, the strongest general baseline here was ordinary cross-entropy plus ORIGAMI’s readouts. The joint objective is worth replicating on independent science tasks with a preselected position rule. I would require calibration against a constant answer and a direct score fit before relying on cross-model maps.

## Training and execution cost

We ran full-parameter training on an Apple M4 Max with 64 GB unified memory using MLX 0.32.5, MLX-LM 0.32.2 and Python 3.12. The three runs took 1,366 seconds combined, including setup, selection and checkpoint rechecks. MLX reported a peak of 10.13 GiB during training. This is the allocator measurement, excluding other processes and system memory.

| Run | Epochs | Best | Best dev loss | Updates | Training tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Cross-entropy | 5 | 3 | 0.62565 | 535 | 909,085 | 530.3 |
| Consistency | 4 | 1 | 0.66609 | 428 | 727,268 | 390.4 |
| Joint | 5 | 3 | 0.64656 | 535 | 909,085 | 445.0 |

The cap and early-stopping policy were shared. Actual spending differed. Joint and ordinary cross-entropy used exactly the same number of updates and training tokens. Wall time varied substantially by epoch, so these single-run measurements cannot establish a speed advantage. Selecting between the two comparison models requires both training runs. The individual cross-entropy result is important for anyone with a single training budget.

Each checkpoint used 3,499 prompts and 241,681 tokens to compile all five receivers, 3,482 prompts and 212,743 tokens for language validation, and 3,475 prompts and 200,517 tokens for science validation. Counts include every option order and exclude padding. Receivers share those passes. A deployed first-only reader can use fewer reads. Transfer fitting and evaluation on saved captures took another 3.8 seconds. The dashboard breaks down compilation and scoring. The JSON also records setup. Download, preliminary checks, independent verification and presentation are separate.


**Deployment checks.** We ran the full study once on MLX. A separate PyTorch MPS smoke run exercised all three one-epoch updates, reloads and receiver fitting without reporting validation scores. We opened 13 exported readers on each backend and compared three examples apiece with saved decisions. All 39 matched on each backend. This verifies portable inference. Independent training replication remains open.

The standalone MLX frozen compiler reproduced all ten receiver coefficient sets and development choices exactly. In separate runs it took 28.9 seconds for the 360M model and 9.4 seconds for 135M after input verification. Five 360M receiver files total about 274 KB. These files require the matching model. Neither figure includes a download.

## Reproduce the experiment

[Notebook](../examples/benchmark/Multitask.ipynb) · [Runner](../examples/benchmark/scale.py) · [Score checker](../examples/benchmark/verify_panel.py) · [Aggregate JSON](../benchmarks/panel-40.json)

Get the [example files](START.md#scripts-and-notebooks) and open the folder containing `pyproject.toml` in a fresh Python 3.12 environment. With just the base installation, explore the saved results without a GPU or downloads.

~~~sh
python -m pip install origami-local
python examples/benchmark/scale.py demo --out panel.html
~~~

Full training is opt-in. It updates separate copies of the model. Give the run a fresh folder outside the repository. Budget at least 12 GB of free storage for both base models, caches, three checkpoints and saved activations. Choose **one** backend.

| Backend | Installation | Shell setting |
|---|---|---|
| Apple Silicon | `python -m pip install 'origami-local[apple,benchmark]'` | `export BACKEND=mlx` |
| PyTorch | `python -m pip install 'origami-local[hf,benchmark]'` | `export BACKEND=torch` |

~~~sh
export INPUTS="$HOME/origami-runs/panel-inputs"
export OUT="$HOME/origami-runs/panel-40"
python examples/benchmark/scale.py train --backend "$BACKEND" --inputs "$INPUTS" --out "$OUT" --download
python examples/benchmark/verify_panel.py "$INPUTS" "$OUT"
~~~

Omit `--download` with prepared files. The runner checks hashes before use. No hosted model calls, dataset scripts or upload steps. The replay page in `$OUT/dashboard.html` shows aggregates. Other files include checkpoints, hidden states and item-level predictions. Keep them private.

Choose `smoke` with a different output folder to exercise one tiny training epoch and receiver fitting. Smoke cannot generate validation results. After training completes, `resume` can finish missing evaluation stages on the same backend. It does not recover interrupted optimizer state. Preserve an interrupted run before starting a fresh training directory. Read the upstream dataset and model terms before sharing any derived artifacts.

## What was measured?

[SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) are base checkpoints. All primary comparisons use the 360M backbone. Each trained copy learns **all five tasks at once**. The [pinned loader](../src/origami/benchmark/panel.py) uses [GLUE](https://huggingface.co/datasets/nyu-mll/glue) and [SuperGLUE](https://huggingface.co/datasets/aps/super_glue). The two [ARC](https://huggingface.co/datasets/allenai/ai2_arc) science tests measure out-of-domain transfer.

| Task | Decision | Fit | Development | Public validation |
|---|---|---:|---:|---:|
| SST-2 | Is the review favorable? | 256 | 96 | 872 |
| MRPC | Do these sentences mean the same thing? | 256 | 96 | 408 |
| RTE | Does the passage entail the claim? | 256 | 96 | 277 |
| CB | Is the claim supported, contradicted or unresolved? | 199 | 50 | 56 |
| COPA | Which cause or effect is plausible? | 256 | 64 | 100 |
| ARC-Easy | Choose the science answer | 0 | 0 | 570 |
| ARC-Challenge | Choose the science answer | 0 | 0 | 299 |

We sampled the fit and development rows from official training data with seed 40. We reserved all labeled public validation items, using their text only to screen for overlap before training. Within the five language tasks we disallowed repeated full source sentences across fit, development and validation, ignoring whitespace and case. Source fields are both sentences for MRPC, premise and hypothesis for RTE and CB, review for SST-2 and premise for COPA. One duplicate reduced the intended CB fit count by one. This does not rule out overlapping fragments, pretraining exposure or repeated public evaluation. Every validation row remains in the denominator.

The primary endpoint is **mean accuracy across SST-2, MRPC and RTE**. We studied CB and COPA previously. They serve as secondary retention checks. We required at least three percentage points of mean improvement over the development-selected comparison, a positive lower 95% paired bound and no regression greater than three points on any of the five tasks. Intervals use 5,000 within-task paired bootstrap draws of connected groups sharing source sentences. They measure item uncertainty at a single training seed. The aggregate report includes macro F1 for the five tasks. This is a local, constrained answer protocol. It has no official leaderboard rank and says little about free-form chat or code generation.

## The three training paths

All three start with the same weights and see the same shuffled batches through their common epochs. Training uses float32 AdamW, learning rate 0.00001, weight decay 0.01, gradient norm clipping at 1, and up to 2,048 padded tokens per update. Groups contain complete cyclic answer rotations. We left-pad nothing, read the last real token before right padding and restrict scores to the current answer letters. Every model can learn from the same rotations.

- **CE** minimizes label cross-entropy on every rotation.
- **Consistency** adds 0.05 times the mean squared deviation of centered answer scores from the item mean, after restoring the original order.
- **Joint** adds ORIGAMI's relational objective to consistency. For each order subtract the question's mean hidden state across orders. Do the same with the embeddings of the correct letters. Encourage those changes to point in the same direction using 0.25 times one minus mean cosine similarity. [Training losses](../src/origami/benchmark/engines.py)

After each epoch, average the first-order and order-averaged development log losses equally per task, then average across tasks. Keep the lowest absolute loss, earliest tie. Stop after two epochs without at least 0.005 nats improvement since the last substantial improvement, with four epochs minimum and a 16-epoch safety cap. Only a run meeting the stopping rule can enter validation. This is empirical early stopping. It gives no mathematical guarantee of reaching a global optimum. Every saved checkpoint is reloaded and its development loss rechecked.

## What each receiver can use

Take all cyclic orders of an item's options. Each answer occupies each letter position once. The simple choices are first order, score averaging, first-state ridge with an intercept and a regularized blend of those scores. The expanded menu adds ridge on within-item activation contrasts and a blend with that fourth input. Each blend uses four-fold out-of-fold predictions from the downstream fits. The backbone itself saw the fit rows. Training-fold labels never come from public validation.

All checkpoints get the **same expanded menu**. A new method must gain two net development answers over averaging. Ties prefer the order listed above. For the competing system, choose between CE and consistency separately on each task by development count, with CE breaking ties. This is a strong alternative that can also use ORIGAMI readouts. To isolate the extra training objective compare joint against consistency with averaging fixed. To isolate contrast information compare the two blends on the same checkpoint. [Readout code](../src/origami/benchmark/readouts.py)

A separate control maps a requested full blend back through the original answer rows using the shortest final-state change, capped at 5% of the state norm. It is compared with direct scoring, the reverse change and a matched-length direction from another question. When the cap is inactive, the inverse produces the same score differences as direct readout. This calculation by itself cannot establish extra answer quality.

The [live steering panel](../src/origami/benchmark/steer.py) actually edits an intermediate residual using the portable controller on the first 24 public rows per language task. The model is now frozen. It uses a separate question wrapper with neutral prompts, other orders, unfiltered directions, coordinate-shuffled controls and a self-review. The experiment checks that clean logits return. These 120 cases are a subset of the 1,713 language questions. Compare live paths only within this panel.

## Transfer and deployment

[Transfer](../src/origami/benchmark/transfer.py) asks if a cheaper or unchanged model can supply the scores normally read from the trained 360M model. Fit paired anchors without consulting correctness labels for the transfer itself. The teacher already learned from labels. Tune on half the development questions and confirm on the rest. Keep rotations together. The bridge must pass the pairing test and improve both absolute and within-question responses over the reference by at least 5% on both halves. It can decline. Compare native source, direct ridge on teacher scores, accepted bridge and mispaired anchors. Rejected maps preserve the source's order average. Teacher agreement measures imitation. Correctness requires independent answer keys.

[Science transfer](../src/origami/benchmark/science.py) uses a different experiment. Train one shared linear direction on centered fit states to tell when the correct option is in slot A. At inference each option takes a turn in A. This gives one score per choice even for new questions with four or five answers. Controls include native scores, first-slot logits, a shuffled-label probe and an equal unit-length blend. No ARC labels set the policy.

Use the trained model and a compact task receiver with no dataset at inference. Keep the receiver with the exact model files it was fitted against. The helper checks model, tokenizer and head compatibility. For a 135M transfer that passed the score-error check, export with `arm="small", transfer=True, experimental=True` and open `INPUTS / "small"`. The exporter declines failed maps and requires explicit research opt-in even if a map passed the score check. The local transfer panel reports how many correct answers the map gained or lost against the best of native, direct ridge, mismatched pairs and the most frequent answer slot. The last control uses the evaluation labels to bound any constant answer. It is descriptive. Never select a method using this table. Test a frozen choice on separate, labeled target cases before using it. Check class collapse, harmful switches and uncertainty.

~~~python
import os
from pathlib import Path
from origami import benchmark as lab

run = Path(os.environ["OUT"])
asset = lab.export_receiver(run, "sst2", run / "review-reader.npz")
with lab.PanelSession(run / "joint", asset, backend=os.environ["BACKEND"]) as reader:
    print(reader.predict({"sentence": "A beautifully shot but tedious movie."}))
~~~

Choose a fresh filename for export. The receiver answers the specified task in its trained format. It requires a compatible local model and does not turn a base model into a general-purpose instruction follower.

## Reading the geometry view

The [read-only diagnostics](../src/origami/benchmark/diagnostics.py) reuse saved states. For each item, collect the final hidden states in a matrix H with one row per order. Subtract the row mean from each row to get D. Let W contain the native output rows for the answer letters. Let P project onto the span of their differences, computed from an SVD after subtracting the average answer row. The dashboard displays the item mean of

`visible fraction = ||D P||²_F / ||D||²_F`

We count no movement as zero. When there are two possible answers, the only direction that affects their relative scores is the difference of their two output rows. A displacement perpendicular to that direction changes both scores equally. In either case other receivers may still use that displacement. This identity applies at the final linear answer head. It gives no guarantee about earlier layers, semantic meaning or correctness.

The dashboard also counts questions whose first-choice answer stays the same through every rotation. Ties go to the earliest letter in each presentation. Order error is the root-mean-square change of centered choice scores about their mean after aligning the choices. Even a perfectly stable model can be consistently wrong. The live edit table separates the magnitude of a change from what the receiver did with it. These are descriptive checks and never select a model.

### Inspect your own example

The [local runner](../examples/benchmark/ask.py) takes one JSON object per line from standard input. After exporting the receiver above, try a pair of fresh reviews.

~~~sh
python examples/benchmark/ask.py "$OUT/joint" "$OUT/review-reader.npz" --backend "$BACKEND" --inspect <<'REVIEWS'
{"sentence":"A beautifully shot but tedious movie."}
{"sentence":"A warm, funny and genuinely delightful film."}
REVIEWS
~~~

Both MLX and PyTorch returned these decisions with the joint checkpoint and its 50,181-byte sentiment reader. The numbers come from a demonstration with invented examples, outside the validation counts.

| Review | First | Reversed options | Receiver | Projected | Change / state norm |
|---|---|---|---|---|---:|
| Beautifully shot but tedious | Positive | Negative | Negative | Negative | 1.03% |
| Warm, funny and delightful | Positive | Negative | Positive | Positive | 0.72% |

Look at `order_answers` first. If those disagree, a change in presentation can change the first answer. Next compare `answer` with `projected_answer`. The first uses the selected receiver. The second applies the smallest requested displacement to a copy of the final state and reads it through the native output rows, subject to the 5% cap. Inspect `relative_norm`, `clipped` and `max_score_error` to see how faithfully the state can reproduce the requested differences. The diagnostic uses all answer orders and never changes the returned answer or the weights. Omit `--inspect` for the normal deployment cost. Timings cover a prediction with a loaded model.

| Receiver | Required fields |
|---|---|
| `sst2` | `sentence` |
| `mrpc` | `sentence1`, `sentence2` |
| `rte`, `cb` | `premise`, `hypothesis` |
| `copa` | `premise`, `question` (cause or effect), `choice1`, `choice2` |

Send only unlabeled strings. Context is limited to 512 tokens including the question template. The runner rejects overlong inputs.

### Skip the fine-tunes

For an inexpensive first run, install either benchmark backend above. The [frozen compiler](../examples/benchmark/frozen.py) fits the same five small task receivers directly on a base model. It needs the source text of public validation rows for duplicate screening. It never uses their labels. It requires neither the three new checkpoints nor the ARC files.

~~~sh
export INPUTS="$HOME/origami-runs/panel-inputs"
export READERS="$HOME/origami-runs/frozen-360"
python examples/benchmark/frozen.py --size 360M --inputs "$INPUTS" --out "$READERS" --backend "$BACKEND" --download
echo '{"sentence":"A warm, funny and genuinely delightful film."}' | python examples/benchmark/ask.py "$INPUTS/model" "$READERS/sst2.npz" --backend "$BACKEND" --inspect
~~~

For the smaller model choose `--size 135M`, a new output directory and `"$INPUTS/small"` when serving. This path learns from fit labels and selects on development, leaving every transformer parameter frozen. It can be used as a standalone check of the frozen arms in the full trial. The [frozen compiler](../src/origami/benchmark/frozen.py) and [receiver implementation](../src/origami/benchmark/deploy.py) also work through Python.

## How to check the claims

- The [independent counting script](../examples/benchmark/verify_panel.py) works from the original Parquet and predictions. It checks file hashes for the datasets, split disjointness, development stopping, scores, model choices, the primary paired differences, transfer agreement, steering counts and ARC answer lookup. It reuses the input pins. It cannot establish that a saved prediction came from a particular model call. Rerun the notebook for that.
- The [public-result test](../tests/test_panel.py) checks the arithmetic of the released aggregate without private files. The [additional paired calculations](../src/origami/benchmark/supplement.py) describe frozen receivers, transfer maps and science performance. These and the geometry view are exploratory. There is no correction for multiple comparisons. Only the registered overall comparison determines the pass flag.
- Keep original weights, run directories, per-question records and exported coefficients outside the repository. For an independent training repeat, change the seed in the notebook and use a fresh directory. This will sample a new fit and development panel. Public validation remains the same.

## Test the position effect

Repeat the [additional order check](../src/origami/benchmark/positions.py) in its own fresh folder after running the full study.

~~~sh
python -m origami.benchmark.positions "$INPUTS" "$OUT" "$HOME/origami-runs/positions-40"
~~~

Try a new three- to five-choice question. This uses only the selected training run. It reports one answer per reading rule. It does not consult an answer key or choose a rule based on the benchmark.

~~~python
import os
from origami.benchmark.positions import ChoiceSession

with ChoiceSession(os.environ["OUT"], backend=os.environ["BACKEND"]) as reader:
    result = reader.compare(
        "What causes a puddle to disappear on a sunny day?",
        ["Gravity", "Evaporation", "Freezing", "Condensation"],
    )
    print(result["first"], result["mean"], result["by_letter"])
~~~

Each row of `centered_scores` refers to one option, each column to a position. Read a column downward to compare the options in a common position. The mean averages each row across positions.

On both tested backends the joint checkpoint initially chose Condensation. Averaging gave Gravity. Comparing each option in position A gave Evaporation. This is an illustrative new question. The differing answers explain why the demo shows every position and leaves the decision to the caller.

## Verify a report in 1.1.1

From the checkout, the base install can run `python examples/benchmark/verify_panel.py --archive`. This checks the published aggregate against its bundled fingerprint, the development choices, counts and arithmetic. It cannot independently reproduce confidence intervals from aggregates alone.

For local runs use `python examples/benchmark/verify_panel.py "$INPUTS" "$OUT"`. Keep the original pinned datasets, fitted receiver files, saved observations, decisions and traces. The checker and `lab.summary(OUT, inputs=INPUTS)` replay the frozen language receivers, recompute paired cluster intervals and the pass decision, refit transfer controls from their locked anchors, and recount science, live steering and transfer results. Experimental transfer export also replays the requested map before packaging it. The CLI adds separate checks of the splits, stopping rule and predictions. Replaying a saved trace cannot verify the original timer or prove that a model produced it.

The dashboard uses a checksum to detect accidental changes after replay. Checksums provide consistency checks within a trusted local workflow. They provide no authentication against an author who can rewrite both data and checksums. Archive any older HTML before resuming if its content differs. `dashboard(..., resume=True)` only reuses identical output.

Interrupted scoring recomputes the predictions from the locked states and reuses a prior file only on agreement. Transfer checks existing coefficients and predictions. New steering traces include timing and a content digest so a completed trace can be scored without repeating the live calls. Preserve any conflicting partial run for inspection. Old incomplete traces lack this recovery information. Training still needs a fresh output directory if it did not finish.
