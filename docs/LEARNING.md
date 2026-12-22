# Adaptive Relational Training

Teach one model several two-choice jobs. Check what it loses after each lesson. Run this when you have labeled examples, a local decoder and a reason to preserve earlier decisions. The original checkpoint stays intact. Exporting a standalone model changes a copy of its final MLP. No inference hooks, prompt memory or adapter loader are required to use the exported copy.

## Run the support desk example

From a 1.4 checkout with Python 3.11 or 3.12, use a local dense Hugging Face safetensors directory. The sample is a plumbing check with tiny invented data. For a real decision, increase the independent monitor and test samples.

~~~sh
python -m pip install ".[art]"
python examples/continual/train.py /path/to/SmolLM2-360M examples/continual/support.json desk --standalone
origami ui
~~~

Choose **Training → Open report → desk/run.json**. Inspect which trials passed, whether the previous weights won and how many earlier correct decisions changed. The UI reads the file locally. The training job runs in Python. Use a fresh output directory each time.

| File | Use |
|---|---|
| run.json | Aggregate monitor and audit results, skill names, settings and measured work. Avoid sensitive names. |
| decision.safetensors | Deployment vector with checkpoint fingerprint and integrity check. Keep learned parameters private. It cannot resume training. |
| model/ | Optional independent Transformers checkpoint. Check the source model’s license before sharing. |

## Train your own sequence

A row looks like `{"prompt":"Where is my package?", "choices":["Billing","Delivery"], "answer":1}`. Answer indices start at zero. Split by source document, customer or incident **before** creating examples. Normalized duplicate prompts and duplicate token sequences are rejected during fitting and audit. This cannot detect all paraphrases or shared provenance.

~~~python
import json
from pathlib import Path
from origami.learning import AdaptiveTrainer, Settings

tasks = json.loads(Path("examples/continual/support.json").read_text())["tasks"]
with AdaptiveTrainer("smollm2", settings=Settings(max_drop=0.03)) as trainer:
    # Optional before the first lesson, using separate labeled rows
    # trainer.protect(must_keep)
    for task in tasks:
        stage = trainer.fit_task(task["name"], task["train"], task["monitor"])
        print(stage["skill"], stage["action"], stage["selected"])
    results = trainer.audit({t["name"]: t["test"] for t in tasks})
    trainer.save_report("run.json")
    trainer.save_update("decision.safetensors")
    trainer.save_pretrained("standalone")
~~~

The alias uses a cached checkpoint. No implicit model download. To deploy the small update later, call `origami.learning.export_update(base, "decision.safetensors", "new-directory")`. Use the identical original model and tokenizer files. Never accept an untrusted update based solely on its embedded checksum.

**Read one answer with ordinary Transformers.** Match the training format exactly, including the leading space on the A and B tokens. A tie means abstain. For consistency tests also reverse the choices and reverse the answer index.

~~~python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained("standalone", local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    "standalone", local_files_only=True, use_safetensors=True, dtype=torch.float32
).eval()
q = "Can you find my shipment?\nA. Billing\nB. Delivery\nAnswer:"
x = tok(q, return_tensors="pt", add_special_tokens=False)
ids = [tok.encode(q + c, add_special_tokens=False)[-1] for c in (" A", " B")]
with torch.inference_mode():
    a, b = model(x.input_ids).logits[0, -1, ids].tolist()
print("Billing" if a > b else "Delivery" if b > a else "Abstain")
~~~

## How the seven parts work

1. **Capability map** measures binary logit margins on the actual receiver in both choice orders. It records first-ordering accuracy, both-correct accuracy, loss, position bias and accuracy after combining two reads.
2. **Relational curriculum** keeps all examples. In adaptive mode, it raises the weight on hard cases and on questions where the relation points the right way but position bias obscures a correct decision.
3. **Learning diagnostics** counts reversed and masked contrasts, the examples gained and lost, and how much the signed contrast moved. These measurements describe behavior. They cannot identify every cause of an error.
4. **Intervention controller** compares the starting point with six trials by default. Each round tries a quarter, half and full step from the same origin. The next round starts at the best feasible point. It keeps the highest current monitor accuracy, breaking ties by lower binary log loss. If nothing improves, it keeps the previous vector.
5. **Relational preservation** stores up to 128 balanced training examples by default, alongside responses at admission. Each prior monitor must stay within three percentage points of its observed peak. The optional `protect` check also rejects any loss of an originally correct decision on a disjoint anchor set. These checks cover measured decisions only. Losses and gains can cancel in a task average.
6. **Consolidation** exports a small vector or adds its rank-one matrix to a separate model. The trainer restores the original matrix even on a failed save. Audit rescoring reconstructs all accepted checkpoints from their vectors. Calling `audit` seals the session against further training. Reserve test rows for this call. Ad hoc `evaluate` calls do not reserve rows.
7. **Training Workbench** shows the recorded trials, earlier-skill loss, checkpoint history and the held-out audit. The loss slider previews feasibility on the existing trials. Changing the actual limit requires retraining.

### Operating limits

Use a single owner per trainer. The implementation uses PyTorch float32 capture on CPU, MPS or CUDA, and CPU NumPy solves. Dense Llama, Mistral, Qwen2 and Qwen3 interfaces have synthetic checkpoint tests. The measured pretrained runs used SmolLM2 on Apple Silicon. The new path supports two single-token continuations and up to 512 input tokens per presentation, subject to the model context. It does not cover free generation, arbitrary losses, MLX-native training or general model retention. Other ORIGAMI training and inference APIs are unchanged.

At most 16 lessons, 512 training rows, 256 monitor rows and 1,024 final audit rows per lesson. Optional protection takes up to 256 rows. At least one decision must initially be correct. Memory defaults to 128 replay pairs, separately from all monitors and optional protected rows. The trainer retains activations in memory. Weight size checks do not bound total RAM. Use small batches of skills and leave memory headroom. On a 32-question monitor, a three-point limit allows losing at most one of 64 presentations on net.

### The update

Let x be the input to the final MLP down projection, h its block's residual output, r the original RMS including epsilon, and w the difference of the two output rows multiplied elementwise by the final RMSNorm scale. Train a single vector a. Add **w aᵀ / (wᵀw)** to the down projection. For hidden width d, define q = wᵀh/r and t = aᵀx/r. The new binary logit margin is

~~~text
(q + t) / sqrt(1 + t(2q + t)/(d · wᵀw))
~~~

This follows by expanding the squared norm of h + w(aᵀx)/(wᵀw). It is exact in real arithmetic for this terminal receiver. The implementation verifies the RMS interface and scores the changed denominator. The fit itself is a regularized least-squares surrogate for the numerator. It gives no optimality guarantee for accuracy.

Rotate the two normalized input rows into their half-difference and mean. Apply the same transformation to residual targets. A unit relative weight gives ordinary per-presentation ridge with twice the ridge coefficient in the unscaled basis. Adaptive training reduces the mean penalty to 0.05 plus 0.25 times the masked fraction. Failed proposals can increase pressure on replay in the next round. A smaller penalty can leave position bias intact even when the answer contrast improves.

**Strategies.** `distill` is the conservative product default (75% admission response, 25% label on replay, ridge 0.1). `replay` uses old labels. `sequential` zeros replay weights. `project` removes update components in the span of remembered inputs. `adaptive` adds priority, relational weighting and adaptive replay. `uniform_bias` keeps priority but restores unit cost on the mean. `no_geometry` also removes the masked-case bonus. `contrast` uses fixed weighting. `shuffled` breaks pair identity within each task as a negative control. Set `Settings(strategy="adaptive")` to try the full experiment. Compare settings on development data before a final audit.

## What happened

Each row summarizes 24 sequences per model. Accuracy averages two independently scored presentations per question, then averages tasks equally. Acquisition is immediate accuracy after a lesson minus frozen accuracy. Forgetting is mean peak-to-final loss across the three earlier skills. A severe drop is any later fall of at least ten percentage points from a skill's best score since its lesson. The last column counts affected runs. All changes are percentage points.

| 360M | Final accuracy | Acquisition | Forgetting | Runs with severe drops |
|---|---:|---:|---:|---:|
| Frozen | 49.91% | — | — | — |
| Unguarded sequential, matched ridge | 52.88% | 7.86 | 6.72 | 15/24 |
| Guarded sequential | 53.45% | 4.04 | 0.76 | 0/24 |
| Guarded replay | 54.01% | 4.26 | 0.62 | 0/24 |
| Guarded distillation | 54.08% | 4.13 | 0.26 | 0/24 |
| Full adaptive | 52.85% | 3.46 | 1.12 | 0/24 |
| Rank-eight AdamW LoRA with replay | 51.89% | 1.90 | 0.35 | 0/24 |

| 135M, transferred settings | Final accuracy | Acquisition | Forgetting | Runs with severe drops |
|---|---:|---:|---:|---:|
| Frozen | 49.47% | — | — | — |
| Unguarded sequential, matched ridge | 52.84% | 6.65 | 4.68 | 15/24 |
| Guarded sequential | 52.03% | 2.88 | 0.56 | 3/24 |
| Guarded replay | 53.38% | 3.94 | 0.54 | 0/24 |
| Guarded distillation | 52.92% | 3.40 | 0.40 | 0/24 |
| Full adaptive | 52.83% | 3.52 | 0.69 | 0/24 |
| Rank-eight AdamW LoRA with replay | 50.93% | 1.31 | 0.40 | 1/24 |

**What can we attribute?** The guard-only comparison above fixes ridge at 0.01 and changes just the allowable drop. This additional comparison was run after the original sweep. The separately tuned unguarded baseline picked 0.001, reached 52.26% and 51.37%, and lost 5.55 and 4.47 points. Guarding helps retention at a real cost to acquisition. On 135M, guarding alone lowered final accuracy. Guarded distillation gained 4.17 points over frozen on 360M (paired 95% interval 3.06 to 5.26) and 3.45 on 135M (2.11 to 4.83). It was selected as a practical default after observing these results.

**The stronger claim failed.** We required a two-point advantage versus the development-selected conventional controller, a positive interval, acquisition within one point and no worse forgetting. Full adaptive minus that controller was −0.41 points on 360M (−1.10 to +0.27) and +0.26 on 135M (−0.58 to +1.12). No evidence of unique superiority. We also required no severe events with acquisition within one point of a control that suffered them. We did not meet that standard. Even guarded distillation lost about 93 earlier correct decisions per 360M sequence and gained about 89 others. The strict per-example option was added after the experiment and was tested separately.

**Why keep the measurements?** At fixed ridge 0.1 the full 360M method reached 57.65% after averaging two aligned reads, but only 15.71% of questions were correct in both orders. Restoring the ordinary mean penalty raised single-presentation accuracy to 54.35%, with 52.71% on 135M. Removing relational priority too gave 54.29% and 53.27%. Shuffling pairs scored 53.96% and 53.01%. The data argue against forcing a contrast objective for a single-read decision.

## Reproduce the study

The [complete aggregates](../benchmarks/learning.json) include every method, per-task values, order sensitivity and costs. In each method row, gap and interval measure full adaptive minus that row. The matched guard-only control is named `open`. The separately tuned unguarded control is `unguarded`. The `matched` row uses no_geometry with the adaptive ridge. The 135M run tests checkpoint transfer on the same public data. Both studies are exploratory. The public validation sets were used in previous releases and pretraining overlap is unknown.

From the repository root, with local disk space for model weights, activations, scores and exports, use a new work folder. Only the explicit download flags request pre-pinned Hugging Face files. Omit them for existing inputs.

~~~sh
python -m pip install ".[art,benchmark]"
export EX="$PWD/examples/continual" PANEL="$PWD/panel-data"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir work360 && cd work360
python "$EX/capture.py" "$PANEL" --download
python "$EX/study.py" tune "$PANEL"
python "$EX/study.py" score "$PANEL"
python "$EX/guard.py" "$PANEL"
python "$EX/analyze.py" "$PANEL"
python "$EX/replay.py" "$PANEL"
python "$EX/export.py" "$PANEL"
python "$EX/verify.py"
mkdir ../work135 && cd ../work135
python "$EX/capture.py" "$PANEL" --small --download
python "$EX/study.py" score "$PANEL" --transfer ../work360/lock.json
python "$EX/guard.py" "$PANEL" --small
python "$EX/analyze.py" "$PANEL" --small
~~~

- SST-2, MRPC, RTE and COPA. Split seed 1452. Exclude normalized validation source fields from training and development across tasks. Each task contributes 256 training questions and 32 monitor questions. Reserve an additional 64 tuning questions per task except COPA with 32. Score 1,657 public validation questions. The loop sees only current and past training and monitor data.
- Four ridge values or four learning rates on two development orders. Choose by final macro accuracy. Freeze the menu before validation. Repeat cyclic orders and their reverses with replay seeds 42, 73 and 117. Average over those runs before 5,000 paired bootstrap draws within task, grouping connected normalized sources. Intervals describe question uncertainty only. Orders and seeds are repeated measurements.
- **Matched work** per primary arm includes 6,066 presentations and 357,286 input tokens including evaluation, eight ridge solves and 24 checkpoint tests. Identical dimensions per corresponding stage. One shared prefill was reused, charged in full to each arm. CPU controller time averaged 0.087 s for adaptive and 0.087 s for distillation on 360M, plus 6.38 s model setup and 36.15 s Metal capture. On 135M the corresponding times were about 0.060 s each plus 1.96 s and 15.92 s. Scoring is recorded separately. The initial 88 development fits took 8.24 s of controller time. Data preparation, serialization and independent export verification are outside those timers.
- The extra QR projection and rank-eight AdamW controls have different arithmetic. AdamW trained both factors for 24 steps of 48 pairs per skill, testing six checkpoints and restoring both factors. They are external checks. Timings are local observations. The comparison does not establish identical FLOPs or wall time across optimizers.
- **Independent export check** on the first adaptive 360M order and seed. The user API reproduced the selected trial sequence 3, 6, 4, preserve. The 20,760-byte update was applied to a fresh model. A separate Transformers process used ordinary logits with no ORIGAMI import, different batching and all 3,314 presentations. Zero changed decisions. Maximum absolute margin error was 0.000061 or less. Other runs used the exact terminal-layer calculation. Recheck after any quantization or runtime change.
