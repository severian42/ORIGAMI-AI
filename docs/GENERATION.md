# Full generative fine-tuning

For removable updates try [Evolve](EVOLVE.md). For a constrained full-weight update see [Relational Invariant Preservation](INVARIANTS.md).

A shift report names a primary and a backup. A support system needs a command it can parse. Can a small model write the right command, switch people when their roles switch and still solve its old tasks?

**Training → Free generation** in the Workbench shows one complete recorded run. Step 24 and step 32 both got all 48 new monitor prompts right. The later checkpoint broke an earlier answer. ORIGAMI kept step 24. The independent audit scored 241 of 256 commands correctly. All 82 previously correct short answers survived on that panel.

For a separate pre-update check, see [Predictive Relational Preservation](PRESERVATION.md). The experiments below omit that option.

## Train locally

Use a Python 3.11 or 3.12 environment from this checkout and an existing, dense Hugging Face decoder in safetensors format. Training reads local files and writes a separate model. Leave free RAM for the base weights, gradients, two AdamW moment buffers, checkpoint copies and activations. Start small.

~~~sh
python -m pip install ".[art]"
python examples/generative/train.py /path/to/SmolLM2-135M trial
origami ui
~~~

The example trains on invented shift reports and stock requests. It always saves an aggregate `trial/run.json` after a completed audit. Open the file under **Training → Open report**. The script writes `trial/model` only after the acceptance checks pass. Exit code 2 after an audit means the checks declined export. Use an empty, new output path each time.

## Use your own prompts

Supply `--data lessons.json`. The four fields are `train`, `replay`, `monitor` and `test`. The first two are arrays. The other two are objects mapping `target` and each protected skill name to arrays of fresh examples. Use the same skill names for monitoring and testing.

~~~json
[
  {"prompt":"Shift log: Ben is primary. Sam is backup.\nCommand:","answer":" page Ben now","pair":"shift-1"},
  {"prompt":"Shift log: Ben is backup. Sam is primary.\nCommand:","answer":" page Sam now","pair":"shift-1"}
]
~~~

Use two distinct prompts and answers per pair. For ordinary unpaired completions, omit `pair` and choose `--strategy distill`. The default example batch takes 16 rows, or eight pairs. Use `--batch` for smaller data. Custom data defaults to EOS stopping and a 64-token generation budget. Use `--stop line` when one line defines a complete answer. For multi-line responses include every newline in the target and use EOS. Serialize any desired chat template before fitting. Prompt and response are tokenized separately without automatically adding special tokens. Include leading spaces where the model expects them.

~~~python
from origami.learning import GenerationSettings, GenerativeTrainer
import json
from pathlib import Path

data = json.loads(Path("lessons.json").read_text())
cfg = GenerationSettings(
    strategy="relational", steps=32, check_every=8, batch=16,
    replay_batch=6, tokens=64, max_length=256, max_lost=0,
)
with GenerativeTrainer("/path/to/local/model") as trainer:
    run = trainer.fit(data["train"], data["monitor"],
                      replay=data["replay"], settings=cfg)
    scores = trainer.audit(data["test"])
    trainer.save_report("run.json")
    decision = trainer.acceptance()
    if decision["passed"]:
        trainer.save_verified("standalone")
    else:
        print(decision["reasons"])
~~~

- Separate train, replay, monitor and test by document, source or entity before formatting. Duplicate normalized prompts and token-identical prompts are rejected. The library cannot detect all paraphrases or prevent reuse across sessions.
- Provide representative earlier skills, including difficult cases. Training monitors select checkpoints. The audit seals a trial. `restart()` discards it and restores the original model for an independent trial. Never tune against the final audit.
- The library's conservative training default is `distill`. The example explicitly opts into `relational` to test pair structure. Use `sft` without replay for plain supervised learning. `replay` uses earlier labels. `shuffled` is an experimental negative control.
- The decoder greedily emits full-vocabulary tokens with no reference text or answer menu. Scoring strips exterior whitespace and requires an exact match and an observed stop. Inputs and outputs are never silently truncated. Appropriately equivalent prose or programs may score as wrong. For external measures `audit(..., predictions=True)` also returns base and selected text, including `None` for unfinished generations. Keep these outputs private.
- The default export check requires a target improvement, at least 80% target accuracy, at least 70% both-correct on any pairs, and zero lost base-correct responses in every protected audit skill. It refuses missing coverage. The thresholds apply to the pooled target. Use separate checks if you have per-task requirements. `save_pretrained` permits explicit research export independent of these checks. Neither export path modifies the source directory.

## What changes inside the decoder

Every parameter is trainable. Gradients reach the embeddings, attention blocks, MLPs and output projection. Forward passes gather only answer positions to avoid materializing full prompt vocabulary logits. The loss averages teacher-forced next-token cross entropy over each response, including its stop token. A decoder cache is used for generation checks. The fit and its checkpoint checks use different paths.

For paired training the receiver is the model's own next-token distribution. Find the first differing token after the common response prefix. Let the desired tokens be u and v and the two logit vectors be z and w. The extra loss is

~~~text
evidence = ((z[u] - z[v]) - (w[u] - w[v])) / 2
loss = softplus(1 - evidence)
~~~

A preference for the same name in both prompts cancels. The loss encourages the preference to change in the correct direction. It is weighted by 0.25. Ordinary cross entropy trains the rest of each answer. This operation requires valid pairs and distinguishes two answer tokens at one prefix. It does not identify arbitrary hidden knowledge.

The retention loss combines 25% replay cross entropy with 75% forward KL divergence from the original decoder across the entire vocabulary at replay answer positions. It starts at weight 0.4. Any monitor exceeding its count of allowed lost answers increases the weight by 50% up to four times the starting value. Passing reduces it toward the original value. Checkpoints compete first on feasibility, then target accuracy, both-correct pairs, fewer protected losses and fewer changes. Exact ties favor the earlier checkpoint. Training can restore the base. A failed training step rolls back. Only complete directory exports are installed.

Supported inputs are local dense Llama, Qwen2, Qwen3 and Mistral interfaces. The study used SmolLM2, PyTorch float32 on Apple Silicon. Small synthetic checkpoints cover all four interfaces on CPU. CUDA is an unmeasured option. Existing MLX training and frozen inference paths are unchanged. This training path allows up to 2,048 tokens, 512 generation steps, 64 checkpoints, 50,000 train rows and 1,024 audit rows per skill. The replay teacher cache has a 1 GB limit. Batch and vocabulary allocations have separate limits. These checks cannot ensure the entire model fits on every device.

## Results

The models started at **0 of 256** exact commands. At 135M, 82 of the 96 earlier answers were correct at baseline. At 360M, 94 were correct. Each table entry averages three runs on the same questions. Both-correct requires the model to write both answers correctly after the relationship switches. Losses are counts of previously correct answers broken in each seed, in order 42, 73 and 117.

| SmolLM2-135M | Commands | Both correct | Old answers lost | Passed all study criteria |
|---|---:|---:|---:|---:|
| Supervised fine-tuning | 91.54% | 83.07% | 0, 0, 0 | 1/3 |
| Rehearsal with labels | 89.32% | 78.65% | 5, 1, 3 | 0/3 |
| Distillation | 87.76% | 75.52% | 0, 1, 0 | 0/3 |
| Relational | **93.23%** | **86.46%** | 0, 0, 0 | **3/3** |
| Shuffled pairs | 88.28% | 76.56% | 0, 1, 1 | 0/3 |

| SmolLM2-360M | Commands | Both correct | Old answers lost | Passed all study criteria |
|---|---:|---:|---:|---:|
| Supervised fine-tuning | 95.57% | 91.15% | 1, 1, 1 | 0/3 |
| Rehearsal with labels | **95.70%** | **91.41%** | 0, 0, 0 | **3/3** |
| Distillation | 95.44% | 90.89% | 0, 0, 0 | 3/3 |
| Relational | 91.80% | 83.59% | 0, 0, 0 | 2/3 |
| Shuffled pairs | 95.70% | 91.41% | 0, 0, 0 | 3/3 |

**Where did it help?** The relational 135M model got 100% of the inventory requests and 86.46% of the shift commands right. On previously unseen wording across both tasks it scored 88.02%. It gained 5.47 percentage points over distillation (paired 95% interval +2.73 to +8.07), and 4.95 points over shuffled pairs (+2.21 to +7.55). Its lead over ordinary supervised training was 1.69 points (−0.65 to +3.91). This is evidence that pairing helped this particular training recipe.

**Where did it fail?** At 360M, the relational model got 100% of inventory requests and 83.59% of shift commands right. It scored 83.85% across both tasks on previously unseen wording. The difference from distillation reversed to −3.65 points (−4.95 to −2.47). The larger model reached a perfect monitor score earlier in two runs. Multiple later checkpoints also passed. The experiment cannot isolate which part of this difference comes from checkpoint choice. All methods spent their full budgets. No training speedup is established.

**What protected old answers?** On the primary probes, supervised training broke one coding answer in every 360M run. The relaxed supervision control and guarded supervision selected the same steps and scored identically on each model. We cannot credit the guard alone. Other strategies also preserved all measured answers in some runs. In 135M rehearsal the arithmetic losses were invisible to the training monitors. A checkpoint should be checked against prompts independent of those used to choose it.

**Cost.** The study ran 36 trials across the six arms, including the relaxed control. On the test machine the 135M relational and distillation fits averaged 6.86 and 6.98 seconds, with about 4.3 seconds per independent audit. At 360M they averaged 12.27 and 12.31 seconds, with about 5.45 seconds per audit. Both sizes changed the pairing of 760 of 768 sampled pairs across the three shuffled-control runs. Pair effects apply to this complete controller, including any differences in selected steps.

### A wider check found regressions

We tested the seed 42 exports with ordinary Transformers in a separate process. Across both model sizes and two training strategies, **all 1,408 stopped responses matched** the original audit, including unfinished responses recorded as missing. The standalone weights carry the behavior.

We then ran an additional exploratory set of 120 prompts per model after fixing the exports. These were never used to select the checkpoint. This check covered two-operation equations, Python return expressions for different functions, and factual completions on subjects other than capitals. The program checker parses a small arithmetic grammar and compares results on eight inputs. It never runs generated Python. Agreement is a bounded test of behavior. It cannot prove that two programs agree on every input.

| Model | Two operations / 48 | Python / 48 | Other facts / 24 | Earlier answers lost |
|---|---:|---:|---:|---:|
| 135M original | 3 | 39 | 19 | — |
| 135M relational | 3 | 45 | 19 | 2 code |
| 135M distillation | 3 | 45 | 19 | 2 code |
| 360M original | 7 | 42 | 23 | — |
| 360M relational | 6 | 43 | 23 | 2 arithmetic |
| 360M distillation | 6 | 44 | 23 | 2 arithmetic |

The 135M model learned eight Python answers and lost two. In both losses it squared a variable where it previously cubed it. The 360M model lost two previously correct arithmetic answers and gained one. For example, it changed its answer to `6 + 7 - 3` from 10 to 11. The low starting arithmetic accuracy leaves little coverage for measuring reasoning retention. Both methods made these same mistakes.

The main audit would allow some exports that the wider check would reject. The evidence supports learning specific commands. It does not support lossless preservation, a universal advantage from the relational term or benchmark-level claims about reasoning and coding. Treat the example checkpoints as research artifacts. Include the relevant types of failure in your own predeclared protection suite before deploying a model.

## How to reproduce

[Machine-readable results](../benchmarks/generation.json) include all arms, per-seed gross losses, setup and evaluation costs and group intervals. The task generator is [cases.py](../examples/generative/cases.py). From an installed checkout with two local SmolLM2 model folders, use new output directories. Outputs include raw predictions and checkpoints. Keep the directories private.

~~~sh
export EX="$PWD/examples/generative"
export SMALL=/path/to/SmolLM2-135M
export MODEL=/path/to/SmolLM2-360M
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$EX/study.py" "$SMALL" local-135 --export
python "$EX/study.py" "$MODEL" local-360 --export
for run in local-135 local-360
do
    python "$EX/analyze.py" "$run"
    python "$EX/standalone.py" "$run" relational --device mps
    python "$EX/standalone.py" "$run" distill --device mps
done
python "$EX/transfer.py" "$SMALL" local-135 --device mps
python "$EX/transfer.py" "$MODEL" local-360 --device mps
~~~

Use `cpu` for verification on machines without Metal. The recorded environment used Apple Silicon, PyTorch 2.8.0 and Transformers 4.57.3. The independent script uses standard Transformers generation with equal-length groups, no ORIGAMI import and no adapter. Outputs are scored as stopped strings. A model may emit different text after the first newline.

### Protocol and costs

- Synthetic inputs. The two tasks were learned together. Given an active person and an unavailable one, emit `page NAME now`. Given stock and requested quantities, emit `order NUMBER units`. Reverse which value has the relevant role in each paired input. Training uses 128 pairs per task. Hold out 64 pairs per task, with disjoint names or number pairs. Half the test pairs use different wording. This tests binding and formatting within a controlled distribution. It does not establish broad instruction following.
- Train on 16 new rows and six replay rows per update. Rehearsal uses 12 examples each from arithmetic, Python return expressions and capital recall. Monitor with 48 new prompts and 12 per earlier skill. Audit 256 new prompts and 32 per earlier skill. Measure correct answers lost individually, even when a different answer improved. The code task uses exact expression strings. The tests have narrow coverage and overlapping task families.
- A preliminary dispatch-only run compared learning rates 0.00002 and 0.00006 on 135M. The larger rate led to more regressions on the monitors. Use 0.00002 for every comparison, weight decay 0.01, gradient norm clip 1, 32 updates, checkpoint checks every eight steps and 10 greedy tokens including a required line ending or EOS. The original model is always a candidate. Use the same seeds 42, 73 and 117, schedule, trainable parameters, forward budgets and padded training positions per seed. Each run performs its own baseline and audit. The weight load is shared per model.
- SFT zeros the replay and pair coefficients. The relaxed SFT control disables the loss ceiling but keeps the same selection and tie rules. The replay control uses earlier answer labels. The distillation control uses labels plus teacher distributions. The relational arm adds the pair loss. The shuffled control rotates eligible second members within the same initial answer token, keeping distinct labels and every individual example. Some pairs must stay intact. See the actual changed counts in the aggregates.
- Controls compute zero-weight terms to isolate effects with the same work. All methods get the same primary forward positions, gradient steps and checkpoint menu. Wall times vary. The experiment does not measure an optimized plain SFT implementation's fastest possible throughput. Trial setup, training and audit are recorded separately. Export and the independent checks are outside the trial timer.
- Before the held-out study we required 80% on **each** new task, both prompts correct in 70% of pairs, and no loss of a base-correct protected answer. This is stricter than the example script's pooled target floor. A unique relational benefit required a two-point gain over matched distillation with a positive paired interval and no additional losses on both sizes. The intervals resample input pairs within tasks 10,000 times after averaging seeds. They describe variation across those pairs. They do not account for reused wording, names, development choices or model-to-model uncertainty. The second size uses the same dataset.
