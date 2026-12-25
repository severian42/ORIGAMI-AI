# Adaptive relational learning

Give a local model a verified lesson. Compare several ways of teaching it. If none reliably improves the complete answers you care about, keep the original checkpoint.

[Evidence on Qwen3 and SmolLM3](ADAPTIVE32_RESULTS.md) · [Training strategies](INVARIANT.md) · [Selection code](../src/origami/evolve/adaptive.py) · [Run the sentiment example](../examples/adaptive32/sentiment_run.py)

**Experimental.** In our first two-model comparison, choosing a strategy on development data failed to beat fixed recipes on new formats. Use this as a way to compare and audit teaching methods. Keep a strong fixed control.

## Run it locally

Use a matching checkout. Install `python -m pip install ".[apple]"` for MLX or `python -m pip install ".[evolve]"` for PyTorch. Start with a verified two-choice task in the [invariant format](INVARIANT.md). Include separate protection examples. The six input splits are the same as [RSI.binary](RSI.md). Keep whole source families together. Supply distinct teaching and evaluation layouts. The task compiler renders both answer orders.

~~~python
from origami import RSI

# task.json is a binary specification with teaching_layouts, labels,
# instruction, records and your own protection panels.
task = RSI.from_json("task.json")
result = task.adapt(
    model_path,
    out="my-comparison",
    backend="mlx",  # use "hf" for PyTorch
    objectives=("augment", "consistency", "worst", "relational"),
    rates=(0.00012,),
    settings={"rounds": 1, "steps": 16, "batch": 16, "depth": 2},
)
print(result["status"], result["choice"], result["updates"])
print(result["comparison"]["scores"])
print(task.verify_adaptation("my-comparison"))
~~~

A Python task created with `RSI.invariant(...)` works the same way. For a model-free check, `RSI.invariant(**example_spec())` from `origami.evolve.tasks` uses an artificial lesson. Use a chat wrapper suited to your model. A binary example uses `"teaching_layouts":["lines","inline","list","short"]` as a top-level setting.

~~~sh
origami rsi adapt task.json --model "$MODEL" --out run-01 --backend hf \
  --objectives augment consistency worst relational --rates 0.00012 \
  --steps 16 --batch 16 --rounds 1 --depth 2
origami rsi verify-adaptation task.json run-01
~~~

The training command exits with 2 for a preserved or blocked result. Recount success means the records agree. Check the returned status before using a skill.

| Result | Meaning | What to serve |
| --- | --- | --- |
| `preserved` | No retained branch cleared development selection. Test generation is skipped. | Original model |
| `blocked` | The selected recipe reached the final audit and failed. | Original model |
| `accepted` | The ordinary final gates and the additional format checks passed. | Use the verified adapter in `final/` within its tested scope |

Use fresh directories. Keep trial records private. A failed run may leave incomplete diagnostic records. A development trial never writes a deployable adapter. The selection is locked before the final refit. A different model fingerprint or adapter identifier stops the process before the test audit. Never retune against failed final cases and reuse those same cases as fresh evidence.

## What the controller sees

1. Each training branch starts from the original model. It trains a small adapter. Standard validation rollback applies within that branch. Only the retained state can compete.
2. The engine measures stopped A/B answers on primary and alternate development layouts, the signed correct-versus-other letter logit gaps, and performance on protected cases. The compiled task already contains test records for input and split checks. Their outcomes are excluded from selection.
3. An eligible candidate must retain previously correct protected answers. A previously valid A/B response becoming invalid also counts as a loss, even when the original letter was wrong. This safeguard applies during development and the final audit.
4. Evolve refits only the selected recipe. A veto ends the run. No runner-up gets a second try at the final test.

For an individual case let `C` be one if every presentation succeeds, `P` the fraction of layouts that pass both orders, `A` mean accuracy, and `m` the weakest signed logit gap. The development score is

`0.60 C + 0.20 P + 0.10 A + 0.10 sigmoid(m / 2)`.

Compare case-by-case with the frozen model. Rank the mean difference minus half its estimated standard error. Require more complete cases and a positive adjusted advantage. Favor more complete cases on equal scores, then stable trial name. This penalty is a heuristic. No confidence guarantee follows from it, particularly for small or related samples. Use `rule="mean"` for an ordinary accuracy selector, `"joint"` for complete cases, or `"no_margin"` to remove the logit term. Raw logits need not have the same scale across models.

The default four objectives compare grouped augmentation, agreement between layouts, a penalty on the worst presentation and a relational target drawn from the better-supported layout. You can also include `random` for shuffled paired examples. See [loss definitions](INVARIANT.md). The model, labels, validation policy, search space and budgets remain externally specified. This is bounded supervised strategy selection.

## Cost and evidence

The controller tries the Cartesian product of objectives and rates, capped at 16 trials. Omit rates to use the task's learning rate. Four objectives and one rate at 16 steps for one round take 64 training updates, plus 16 if a winner is refitted. Probes, setup, protected replay, decoding and audit add work. Per-trial `decision.json` records work and timing. `selection.json` includes paired gains and losses, protected counts including the format checks, uncertainty and the exact choice. `result.json` includes total updates and elapsed time. `verify_adaptation` replays the selection from persisted observations and verifies the final run if one exists. It checks internal consistency. It cannot recover model outputs independently or authenticate records against a malicious author.

For your own trainer, `origami.evolve.StrategyEvidence` takes ordered case IDs, ordered layout names, Boolean hits and real gold-minus-foil margins of shape `[cases, layouts, 2]`, and an aligned Boolean vector of protected hits. Pass the frozen record and a mapping of candidate names to records into `select_strategy`. Supply the same ordering of protection prompts and append answer-validity flags if needed. This low-level API has no access to your model and cannot export a skill.

## Reproduce the full-answer integration check

With a local Qwen3-1.7B and the pinned SST-2 data prepared by the [previous example](INVARIANT_RESULTS.md#reproduce), run the following.

~~~sh
python examples/adaptive32/sentiment_run.py "$QWEN" prepared trial --backend mlx
~~~

This example uses 32 training reviews, one round per method, two answer orders and multiple development layouts. It exercises the public workflow independently of the raw research comparison. The public review sample was reused for integration testing. Replace the demonstration protection records before deployment.
