# Evolve 3.5 · Adaptive Learning Strategy Discovery

Imagine teaching a local model to find the higher of two invoices. It often picks invoice B. You reverse the order. If it still picks B, it may have learned a shortcut. A stronger test asks it both ways, gives it other practice, and asks again.

`Evolve.discover` tries three training recipes, spends the rest of one budget on a single candidate and gives you a decision you can inspect. Use this when you have paired questions, a known answer transformation, and a reason to suspect that what works depends on the model. The extra search can cost more learning than it returns. [Read the measured trade-off](DISCOVERY_RESULTS.md) before deciding whether to use it.

## Try it

From the matching checkout, choose a backend. Install `.[apple]` for native MLX or `.[evolve]` for PyTorch with Hugging Face checkpoints. The base install runs the [illustrative replay](../examples/discovery/demo.py).

~~~sh
python examples/discovery/demo.py
python examples/discovery/local.py "$MODEL_DIRECTORY" --backend mlx
# Or use a supported local PyTorch model
python examples/discovery/local.py "$MODEL_DIRECTORY" --backend hf --device cpu
~~~

The [invoice example](../examples/discovery/local.py) is a wiring check. It compares eight training pairs, four development pairs and four holdout pairs. Its output includes raw development scores and holdout margins. Keep those private.

## Bring your own model

For example, use paired rows of the following form. Set the first answer by a reliable independent check. Use the inverse map only if the second prompt really has the corresponding answer.

~~~python
pair = {
    "id": "invoice-17",
    "x": ["A costs $16. B costs $23. Which costs more? Answer:",
          "A costs $23. B costs $16. Which costs more? Answer:"],
    "y": 1,  # index 1 is B, and the reversed answer is index 0
    "stage": 1,
}
~~~

With separate lists `teach`, `dev`, `old` and `unseen`, run the comparison in a fresh session.

~~~python
from origami.evolve import Evolve, EvolveConfig, StrategyDiscovery

budget = StrategyDiscovery(blocks=12, pilot=2)
cfg = EvolveConfig(depth=4, rank=8, batch=8, candidates=0, tokens=6)
with Evolve(model_directory, backend="mlx", config=cfg, max_weight_gb=8) as model:
    report = model.discover(
        train=teach, development=dev, protected=old, holdout=unseen,
        labels=[" A", " B"], inverse=[1, 0], plan=budget, keep_evidence=True,
    )

StrategyDiscovery.verify_decision(report)
rec = report["receipt"]
print(rec["winner"], rec["action"], rec["block"])
print(report["holdout"], report["work"], report["seconds"])
~~~

For PyTorch set `backend="hf"`. You can omit `protected` or `holdout` for a dry run. Without protected examples the selector has no preservation signal. The controller cannot tell whether two natural-language prompts are true inverses. It also cannot detect semantic overlap across splits. Group by original source **before** splitting. Never optimize on the holdout.

* `labels` are 2–128 distinct single-token options under the selected tokenizer. Check spaces and unknown tokens yourself. Only those logits compete. Free generation may produce something else.
* `inverse` is a permutation of the label indices that undoes itself. For left, center, right use `[2, 1, 0]`. `y` is the forward integer index. `stage` is an optional training difficulty from 0 to 99.
* IDs and prompts must be distinct across splits. Use 2–512 pairs in each of training and development. Optional protection and holdout each accept up to 512. An even batch counts individual prompts. Use complete batches of pairs. For batch 8, the training count is a multiple of four.
* One block is `sweeps` passes of the same length over training, with feedback each pass and evaluation after the block. Default 1, maximum 16. The controller allows up to 256 blocks and the built-in trainer at most 65,536 updates per call. Size the job **before** running. Each strategy can retain an optimizer and snapshots. Set a small batch on memory-constrained systems.
* This experiment uses the session's model, rank, depth, seed, batch, learning rate, context and relative update limit. Discovery has its own work limit and loss. Standard `fit` rounds, generation, routing, search, projection and other objectives are separate. It leaves the normal Evolve workflow unchanged.

## What happens to one budget?

| Stage | Blocks spent | What the controller can know |
|---|---:|---|
| Frozen read | 0 training blocks | Which development pairs and protected pairs already work |
| Plain trial | 2 | Mean cross-entropy over both orientations |
| Harder-side trial | 2 | Half mean cross-entropy, half average of each pair's larger loss |
| Active trial | 2 | [Reciprocal training](MASTERY.md) with feedback-driven rehearsal |
| Continue one trial | 6 | Same adapter, optimizer moments, sampler, feedback and learning-rate clock |
| Measure a locked checkpoint | 0 training blocks | Optional paired gains and losses on fresh inputs |

The winner gets eight blocks of practice. A fixed method gets twelve. All start with the same adapter. Each follows a cosine learning rate over the original budget. The initial and final reads cost real time. `work` counts updates, vocabulary rows and padded positions, including the discarded pilots. `seconds` includes the discovery call and restoration. `setup_seconds` is separate. Real sequence lengths, device time and memory can differ even with equal update counts.

### How selection works

For each direction subtract the largest competing logit from the correct logit. Strictly positive means correct. A tie fails. Let `m` be the smallest of the four margins across both directions and the final two pilot observations. The score averages this expression over development pairs.

~~~text
0.50 × both directions correct at both observations
+ 0.25 × both correct now
+ 0.15 × fraction of directions correct now
+ 0.10 × sigmoid(clip(m, −50, 50))
~~~

These are fixed engineering weights. Two observations provide short-term evidence, with no guarantee of long-term persistence. Logit scale can affect the last term. `rule="accuracy"` uses current individual accuracy. `"joint"` uses current complete pairs. `"shifted"` cyclically misaligns reverse margins during ranking as a negative control. Ties favor the first declared strategy.

If a pilot loses a previously successful protected pair at its last observation, it cannot win. If all fail, the controller stops. Among the winner's visited checkpoints that preserve these successes and strictly improve the development pair count, choose the most complete pairs, then most individual successes, then lowest average worse-side cross-entropy, then earliest. A protected pair that was only half right at baseline has no protection. Supply a separate audit for broader capabilities.

* Inspect `baseline_readout` and `trace[strategy][block_index]["development"]`. A constant choice with balanced questions can score 50% individually and zero complete pairs. `choices` counts strict first choices per label. `ties` counts ambiguous readings. `pooled` asks what the existing reciprocal decoder could recover by combining the two sets of logits. It cannot influence training or checkpoint selection. Investigate a large gap between pooled and individual results before increasing training time.
* `winner` names the pilot chosen for more practice. `action="preserve"` means the original checkpoint won the final comparison, even if a pilot was chosen. `"audit"` marks a candidate for independent scrutiny. Neither action serves a candidate.
* `holdout` compares the selected checkpoint to the starting checkpoint after selection. Inspect `lost` as well as `gained`, and check that the named margins moved correctly. The result cannot change the choice. If the decision is preserve, both readings use the original checkpoint.
* The starting adapter is restored on success and on training exceptions. Discovery does not write a deployable file, modify the pretrained weights, or authorize a later refit. A later refit needs a new independent evaluation. Standard [Evolve verification](RSI.md) still applies to deployable lessons.

## Bring a different strategy

`StrategyDiscovery.run(reference, streams)` works without Torch or MLX. Supply a `DiscoveryFrame` at block zero and a dictionary of **independently resumable iterators**. Each iterator yields one frame after each completed block. The [score-only demo](../examples/discovery/demo.py) shows the interface. The [MLX runner](../examples/discovery/live.py) actually trains, suspends, restores and stops trials.

Each frame binds a checkpoint ID, ordered development IDs, integer targets `[pairs, 2]`, logits `[pairs, 2, classes]`, and optional named Boolean successes. Supply the previous checkpoint as `parent`, a one-based consecutive block and an equal positive integer `work`. Use content IDs for real adapters. The caller owns state isolation, cleanup, truthful counters, independent labels and any blind test. The controller checks shape, continuity, identical targets and declared work. It cannot inspect a foreign optimizer or prove actual cost.

`controller.verify(reference, fresh_streams, receipt)` recomputes the decision. Use recorded evidence for the fresh iterators to avoid retraining. With `keep_evidence=True`, the built-in API saves up to two million development scores in the returned report. `StrategyDiscovery.verify_decision(report)` checks the decision from those scores. Decision replay cannot certify the truth of labels, wall time, the holdout report or the origin of the observations. Keep an independent copy of the original records.

[Reproduce the comparison](../examples/discovery/README.md) · [API](API.md) · [Results](DISCOVERY_RESULTS.md)
