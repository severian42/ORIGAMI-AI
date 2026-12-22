# Evolve with a review queue

If an application knows how to handle just four requests, a fifth one needs somewhere to go. Teach Evolve which requests fall outside the task. Give it similar, unsupported requests at training time and keep separate examples to calibrate and audit that decision. Treat any generated text as a proposal. Your application still owns output validation and dispatch.

## Run the working example

Use Python 3.11 or 3.12. The example comes with the package. Replace the model with a compatible local safetensors directory and omit `--download` to stay offline.

~~~sh
python -m pip install "origami-local[evolve]==1.9.0"
origami evolve init --review --counterfactual 0.5 alerts.json
origami evolve run --model smollm2-135m --download --lesson alerts.json --out trial --predictions
~~~

This synthetic drill asks which alarm needs attention. Previous severity comes before or after current severity. Each pair holds history fixed and flips the current value. Unknown and maintenance states belong in review. Run with `--counterfactual 0` when creating another lesson to compare an identical paired curriculum with the extra loss disabled.

Open `trial/index.html`. The first view shows the actual export decision. Check coverage, the worst class and **Force adapter on**. Open the matching `predictions.jsonl` under **Inspect individual decisions** for missed targets, previously correct answers lost, unsupported activations and other changes. This optional file includes original prompts and outputs. Keep it private. The standalone report contains scores and skill names. It never embeds that file. The browser checks a SHA-256 digest locally and requires Web Crypto and a file under 32 MB. Clear the view after use.

Exit 2 means the run completed and export was blocked. Read the evidence and keep the base model. Exit 1 means a run error. A passing run produces an adapter. Compare an individual request with the frozen model using the same checkpoint.

~~~sh
origami evolve compare trial --model smollm2-135m --text "Alert 981 on mail.\nPrevious severity: HIGH\nSeverity: UNKNOWN\nAction:"
~~~

## Keep exact constraints outside the model

A pass covers the examples in that run. In a separate probe, the adapter declined UNKNOWN and MAINTENANCE but answered all eight unfamiliar severity values, including MEDIUM and DEFERRED. Do not rely on a learned switch to enforce a fixed vocabulary. The [structured example](../examples/generative/review_alert.py) checks case-sensitive fields before inference and rejects a result that contradicts the policy. These additional checks were written after the probe and are separate from the reported model scores.

~~~sh
python examples/generative/review_alert.py trial --model ./model --number 981 --previous HIGH --current DEFERRED
~~~

When a rule completely specifies the answer, use it directly. For free text, test entire unseen topics and report their error rate separately. A small pooled error rate can hide a complete miss on one topic.

## Use your data

Prepare ordinary target rows following [the lesson guide](LESSONS.md). Supply a JSON object with **fully formatted** unsupported prompts. Match the target wrapper exactly. Include the hardest nearby topics. These three lists must be distinct. This miniature example only illustrates the file format.

~~~json
{
  "train": ["Ticket: I need to change my address.\nQueue:"],
  "calibration": ["Ticket: Can I change my registered address?\nQueue:"],
  "test": ["Ticket: Where can I update my postal address?\nQueue:"]
}
~~~

Use 1–256 training, 1–256 calibration and 1–1,024 test negatives. Prefer dozens or hundreds of independent examples and hold out whole topics. A tiny panel cannot establish a reliable error rate. Split by person, event or source before forming contrasts. Use fresh outputs for each attempt.

~~~sh
origami evolve prepare tickets.csv --prompt message --answer queue --template "Ticket: {text}\nQueue:" --unsupported outside.json --max-false-activation 0.05 --min-class-recall 0.8 --out lesson.json
origami evolve run --model ./model --lesson lesson.json --check
origami evolve run --model ./model --lesson lesson.json --predictions --out tickets
~~~

Add `--pair pair_id --counterfactual 0.5` for genuine two-row contrasts. Each pair needs different answers and stays in a single split. Keep the earlier event fixed and change the decisive current event. This option is for paired data only. Evolve cannot construct reliable alternate histories from arbitrary unlabeled text. With a source that already has official splits, assemble the [Python workflow](EVOLVE.md#bring-a-real-task) explicitly. Keep discovery questions, teaching examples, calibration, validation, anchors and audit prompts disjoint. Passing `--labels` also accepts digit strings from CSV. Use a separate class floor only when exact answers are meaningful classes.

## Python

Given a validated selective lesson (for example the one generated above), this runs the same training and audit. The progress callback receives dictionaries with stage, round, elapsed seconds and cumulative work. Provide a private output directory.

~~~python
import json
from pathlib import Path
from origami import Evolve, EvolveConfig
from origami.evolve import validate, load_verified

d = json.loads(Path("alerts.json").read_text())
validate(d)
outside = d["unsupported"]
expected = {r["prompt"]: r["answer"].strip()
            for rows in (d["lessons"], d["discover"]) for r in rows}
root = Path("trial-python")
root.mkdir(mode=0o700)
model = "./model"
with Evolve(model, config=EvolveConfig(**d["settings"])) as m:
    m.fit([r["prompt"] for r in d["discover"]], d["validation"],
          verify=lambda q, a: expected[q] == a,
          anchors=d["anchors"], lessons=d["lessons"],
          calibration=d["calibration"], scaffold=d.get("scaffold", ""),
          unsupported=outside["train"], reject_calibration=outside["calibration"],
          progress=print)
    report = m.audit(d["test"], unsupported=outside["test"], records=True)
    m.save_report(root / "report.json")
    m.save_predictions(root / "predictions.jsonl")
    if report["accepted"]:
        m.export(root / "skill.safetensors")

if report["accepted"]:
    with load_verified(model, root / "skill.safetensors", root / "report.json") as live:
        for result in live.decide(["Alert 992 on mail.\nSeverity: UNKNOWN\nAction:"]):
            print(result["action"], result["answer"], result["reason"])
~~~

For a custom Python run, opt in with `EvolveConfig(scoped=True, selective=True)`. The supported input switch and the extra decision must both pass. In selective mode `decide` returns review on rejection or missing completion. `generate` returns None for such cases. A request explicitly invoking an existing skill can call `generate(..., fallback=True)` to use the base on bypass. The protected audit uses that path. The target and unsupported audits use selective dispatch. `original=True` always requests the base. The switch alone cannot tell you whether a generated label is valid. A correct-looking response can still be wrong. Keep a human review path.

## How it works and what it costs

- **Boundary.** The original prompt switch guards existing skills. A second linear classifier fits balanced ridge regression on frozen final-layer mean and last-token states plus signed hashed word and character n-grams. It uses at most 256 lessons, 256 discovery questions and 256 negative training examples. A separate negative calibration panel sets a cutoff above the highest disallowed score, with a zero floor. No audit example adjusts it. The default maximum false activation rate is zero. The budget is an observed test veto, never a guarantee on future inputs. Measure target misses too. A cautious switch can refuse useful requests. The extra frozen prefill is counted in scope positions. Up to 2,048 prompt token sequences and scalar scores are cached in memory per session and cleared on close.
- **Counterfactual training.** At the first differing answer token, compare both correct-versus-swapped logit gaps under their common prefix. Add `weight × softplus(1 − mean gap)` to the loss, averaged across teaching pairs. A common preference for one token cancels. Ordinary cross-entropy still teaches the answer. This uses the existing teacher-forced logits. It defaults to zero. Compare both-pair accuracy and forced-on interference before adopting it.
- **Evidence.** Each target answer receives a class number in order of first occurrence. Recall counts refusals as misses. Targets need to improve over baseline and meet the configured aggregate and pair floors. Any protected loss, excessive unsupported activation, failed class floor or lack of promotion blocks export. Any nonempty completed answer on an unsupported task counts, even when the application would discard it. Never select a threshold on this final panel.
- **Integrity.** Use trusted files and `load_verified`. New exports carry a digest of the complete audited report alongside the tensor checksum. Legacy 1.7 reports have structural checks and their original fold identifier only. The low-level mount method does not approve a report. Checksums cannot authenticate the author. The Workbench checks score consistency and displays the recorded outcome. It does not load model weights.
- **Costs.** Compare against a cheap classifier, retrieval prompting and supervised replay with the same label access. Count setup, verification, frozen prefills, generated candidates, training, validation, audit and any human review. An equal update count alone leaves costs unmatched.

## Limits observed in development

On a local SmolLM2-135M synthetic exercise at seed 42, both the paired curriculum alone and the additional 0.5 contrast weight solved 32/32 complete pairs and activated on 0/48 unsupported prompts. Both preserved 114 originally correct protected answers with routing. Forced activation lost 15 and 31 respectively. No added accuracy benefit was demonstrated.

A separate reused four-queue BANKING77 check scored 145/160 with no protected losses. The new switch activated on 56/222 unsupported prompts, including 45/80 from two topics withheld from its training. The 5% limit correctly blocked export. This was a regression check with extra supervision, a single model and previously examined data. Unknown categories remain difficult. In a post-hoc replay with the same forced outputs, removing the hidden-state features yielded 143/160 with 56 activations. Removing the lexical features yielded 113/160 with 41 activations. This comparison does not establish a unique advantage for the combined representation.
