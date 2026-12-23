# Which correction should I teach first?

Suppose your review queue holds twenty confirmed mistakes. You have time to train on four. The model can be quite unsure about a review that teaches it very little. It can also confidently get a whole family of reviews wrong.

**Predictive Relational Learning** estimates how teaching a candidate would affect the model on other examples. It runs gradient calculations on a fresh adapter before spending an optimizer step. You can inspect the forecast and walk away with the model unchanged.

**Choose your workflow.** If you are still buying labels, start with [DecisionGuide](DECISION_GUIDE.md). If you already have trusted corrections and can set aside labeled examples that represent future work, try this planner. For a cheap baseline, keep using uncertainty. Forecasts are experimental, and a good ranking can still produce a worse adapter.

## Try it locally

Use the [same checkout and package version](DEVELOPER_GUIDE.md) and a compatible local checkpoint. From the repository root, preview a small synthetic sentiment lesson. The example uses a fixed 8 GB checkpoint limit. Allow more memory for training and the planner.

~~~sh
python examples/v22/guided.py --model "$MODEL" --family smol \
  --backend mlx --plan relational --references 4 --budget 4 --preview
~~~

For a dense Hugging Face SmolLM3 checkpoint with PyTorch, change the backend to `hf`. For the 8-bit LFM3-Omni MLX text tower, change the family to `lfm` and keep `mlx`. No D1 checkpoint or network is needed. Install the corresponding `[evolve]` or `[apple]` extra.

To train, replace `--preview` with `--out first-plan` using a new directory. The example stops early for a nonpositive forecast. It also checks an alternative wording of the test questions before export. Use `--data path/to/reviews.jsonl` for the [five-split input format](DECISION_GUIDE.md#bring-your-own-examples). In this demo only, the first N practice pairs are reserved for planning. Shuffle or stratify them before looking at results. The synthetic fixture may already be solved.

## Three roles for real examples

| Role | What the model may see | Where it enters |
|---|---|---|
| Corrections | Verified answers in both option orders | Selection and, if chosen, practice |
| References | A separate labeled sample of the work you expect to do | Forecast gradients only |
| Validation and final test | Independent, previously unused cases | Rollback, then one final decision about export |

Keep the usual seed lessons, calibration and protected anchors separate too. Reserve whole documents and underlying events. The library checks normalized prompts, prompt tokens and some pair IDs. It cannot detect a paraphrased duplicate, authenticate a verifier or decide whether two questions truly are complementary. A trusted checker must confirm each endpoint. A single human-approved label can imply both endpoints when the only difference is a swap of the two options.

Each pair has the same `pair` value on both records, distinct prompts and two different single-token answers. The following is one candidate.

~~~python
pair = [
    dict(pair="r7", prompt="The jokes fell flat. A bad, B good. Reply A or B.", answer="A"),
    dict(pair="r7", prompt="The jokes fell flat. A good, B bad. Reply A or B.", answer="B"),
]
~~~

## Use the API

`common` holds `anchors`, `lessons`, `calibration` and `validation` in the [Evolve training format](API.md#training-session). Supply fresh `tests` including protected skills, plus a dictionary of complementary pairs under a changed wording. Replace the checker with a trusted function that returns a Python boolean. Never feed the final test or its rewordings to the planner.

~~~python
from origami import Evolve, EvolveConfig

def try_corrections(model, corrections, references, verify, common, tests,
                    reworded, *, backend="mlx"):
    cfg = EvolveConfig(rounds=1, steps=12, candidates=0, rehearsal="paired",
                       tokens=5, stop="eos", scoped=True, step_projection=True,
                       lr=0.00012, counterfactual=0.2)
    with Evolve(model, config=cfg, backend=backend, max_weight_gb=8) as student:
        plan = student.plan_corrections(
            corrections, references, budget=4, verify=verify
        )
        print(plan.estimate())
        if plan.estimate()["score"] <= 0:
            return None
        job = {**common, **plan.job(require_positive=True)}
        transfer = {"reworded": reworded}
        student.preflight(**job, tests=tests, transfer=transfer)
        student.fit(**job, verify=verify)
        report = student.audit(tests, transfer=transfer)
        student.save_report("report.json")
        if report["accepted"]:
            student.export("skill.safetensors")
        return report
~~~

The example writes new files only. Keep IDs and individual scores private. The report contains aggregate scores and the panel names you supply.

- `plan.forecasts` has one `CorrectionForecast` per pair, in input order. Inspect `pair`, `wrong`, `uncertainty`, `gain`, `downside` and `score`. The error count treats a tie as unresolved. A forecast measures local loss in natural log units. It is neither a probability nor a count of future correct answers.
- `plan.selected(strategy)` gives the ordered IDs. `plan.estimate(strategy)` returns a joint estimate with `gain`, `downside`, `score`, `at_risk` and `references`. The at-risk count includes every reference with a negative first-order estimate, even a tiny one.
- `plan.job(strategy)` provides practice arguments for this session. A positive forecast is optional unless `require_positive=True`. Keep the original verifier for `fit`. Budget counts **pairs per round**. The order is fixed before training. Later rounds admit the next set into the cumulative archive.
- `relational` is the default plan strategy. `alignment` uses mean binary loss on each option order independently. `uncertainty` uses the paired student probabilities. `random` shuffles with the configured seed. The planner computes all four strategies for comparison. Use plain `DecisionGuide(strategy="uncertainty", ...)` for inexpensive sampling without gradient probes. Small numerical differences in batching can change close ranks.
- Use at most 128 correction pairs, 2–64 reference pairs and 32 selected pairs across rounds. The gradient storage estimate must fit within 512 MB. Model weights, activations and temporary allocations are additional. Lower rank or depth when necessary. No scaffolding, selective routing or generated candidates. One plan per session.
- Optional `transfer` accepts 1–8 named panels of 1–128 pairs each. In each panel the correct token must outrank its alternative in both orders. A previously correct pair lost or a panel with no complete baseline pair blocks export. The check follows deployed routing and treats ties as failures. It checks conditional choices. Keep ordinary greedy generation tests too. A mounted adapter supports `student.check_transfer(transfer)` for fresh diagnostics. This never revises its existing report.

## Did the model learn the relationship or a letter preference?

For each protected panel, compare `before` and `after` in `report["transfer"]`. Suppose the correct answer beats its rival by 4 logits in one order and loses by 2 when the meanings flip. The average evidence is positive, yet the model prefers the same letter twice. It fails the pair.

For gold margins `a` and `b` the shared signal is `s = (a+b)/2`. The order-dependent component is `d = (a-b)/2`. The weaker margin is exactly `s − |d|`. Both choices are correct precisely when `s > |d|`, with ties unresolved. This identity is independent of the forecast.

- `correct_signal` counts positive averages. It describes a hypothetical decision that combines two reads of the same case. It does not earn audit credit.
- `same_choice` counts pairs with opposite margin signs. `wrong_both` counts two negative margins. `tied_pairs` counts pairs with at least one tie. These three counts plus the number correct in both orders equal the panel size.
- `mean_signal` and `mean_abs_offset` summarize the components in logits. A larger offset can also come from a change in question wording. Only call it a letter preference when the labels are the only change.

## What is being predicted?

For one reference pair let `a` and `b` be the correct token logit minus its rival in each question. The pair loss is

~~~text
L = log(1 + exp(-a) + exp(-b))
~~~

A large positive margin in one order cannot cancel a wrong answer in the other. Compute a correction gradient `g` on the actual LoRA tensors using response cross-entropy including the stop, plus the configured paired contrast. Let `d` be its clipped, bias-corrected Adam direction at empty optimizer state. With learning rate `η` the estimated reduction for reference j is

~~~text
gain[j] = η · dot(gradient(L[j]), d)
score   = mean(gain) − mean(max(0, −gain))
~~~

The second term charges estimated regressions again. After each greedy pick, recompute the Adam direction for the mean gradient of the proposed group. Two individually helpful corrections can interfere or duplicate each other. The cheap comparator ranks `1 − abs(p₁ − p₂)`, where each p is the conditional probability of the same letter in the two orders.

The approximation omits later optimizer moments, anchor and seed mixing, finite-step curvature, clipping of the resulting adapter and routing changes. At initialization, the zero second LoRA factor makes weight decay contribute zero first-order output change. Gradients still cost computation. The planner uses one backward pass per correction and two per reference including the alignment comparator. The logged time excludes loading, review, validation, training and testing.

## What would falsify the forecast?

Seal the rankings before training. Apply corrections separately from the same initial state and measure loss on a third sample. Then train the selected groups, holding steps, seed examples and audits fixed. Track the number of newly broken answers as well as net gain. If the outcome changes when you rephrase the question, treat that as a product failure even when the original test passes. A perfect validation set cannot meet Evolve's strict improvement requirement. Choose a representative validation panel before the experiment and keep the original model when there is no room for a verified gain.

## Relational Signal Preservation

[Train and audit swapped-choice pairs](SIGNAL_PRESERVATION.md) with `EvolveConfig(interference=0.4, counterfactual=0.4, candidates=0, rehearsal="paired")`. Experimental on PyTorch and MLX. The penalty targets unequal margins. Test transfer on unseen formats before export.
