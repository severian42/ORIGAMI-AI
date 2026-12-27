# NEXUS 1.1 · Relational Homeostasis

A model starts cancelling every pickup after a lesson about transferring bookings. Has it lost the distinction between reserving and cancelling? Or can it still distinguish the requests while choosing the wrong answer?

This local research preview turns that question into a training decision. It compares several updates inside one shared Evolve adapter, measures what each one would disrupt and can restore an individual transformer block or the whole previous state. No skill router, retrieved examples or inference-time answer choices are required.

**Scope.** Dense, tied, full-attention SmolLM3 and Qwen3 on Apple Silicon through MLX. The study uses SmolLM3-3B and Qwen3-1.7B. Checkpoints and standalone research copies remain provisional. The normal [Evolve job](UNIFIED50.md) workflow is separate. [Previous NEXUS result](NEXUS_RESULTS.md) · [Full experiment](../examples/homeostasis/README.md).

## Start small

From a checkout containing `HomeostaticLearner`, point `MODEL` to an unquantized local model directory.

~~~sh
python -m pip install '.[apple]'
python examples/homeostasis/demo.py "$MODEL" "$HOME/nexus-home-demo"
~~~

The demo teaches and revisits two tiny home automation tasks and checks copying. It never executes text. These examples demonstrate wiring. They are much too small to certify a model.

## Train your own curriculum

Supply three separate dictionaries keyed by skill name. Each value is a list of adjacent pairs with different correct answers. Each record has two strings, `prompt` and `answer`. Plain completions use a leading space and a newline stop. Separate changes that should reverse an answer from new wordings that should preserve it. Hold out entire wordings, identities and source groups where possible.

~~~python
from origami import HomeostaticLearner, HomeostasisConfig, verify_homeostasis

settings = HomeostasisConfig(depth=3, rank=16, steps=64, mode="paired")
folder = "private-job"
with HomeostaticLearner(model_path, config=settings) as learner:
    learner.fit(
        teach,
        dev,
        order=["reserve", "handoff"] * 3,
        protect=["copy", "arithmetic"],
        folder=folder,
    )
    print(learner.inspect(dev["reserve"])["summary"])
    print(verify_homeostasis(folder))
    print(learner.audit(teach, dev, heldout, folder=folder))
~~~

The demo's `data` function provides a working input schema. The dictionary keys must equal the union of the order and protection names. Repeated names revisit the same teaching set. Protected skills have their own trusted practice pairs. The controller also consults separate development pairs for protection. Trusted labels come from the developer or an independent verifier. The model does not verify its own corrections.

A visit attempts `steps` AdamW updates. It starts from the previous decision and resets optimizer moments. Visits to a lesson reduce its learning rate by the inverse square root of the visit count. A cosine schedule operates within a visit. The standard batch contains five whole skill pairs and one protection pair. Once previous lessons exist, up to two of the five come from Evolve's coverage-balanced rehearsal archive. Identical seeds reproduce these draws across the four modes.

### Resume and inspect

Call `fit` again with the same settings and inputs. An interrupted visit restarts at its beginning. The last complete visit stays authoritative. A file named `STOP` in the run directory requests a stop at the next budget check. Clear it before resuming. Use one writer and a private folder for each curriculum.

~~~python
with HomeostaticLearner.open_run(model_path, folder) as learner:
    print(learner.generate(["Cancel the ride for B.\nReply:"]))
    learner.load(folder, visit=0)
    print(learner.generate(["Cancel the ride for B.\nReply:"]))
~~~

`visit=0` selects the input checkpoint, including any knowledge or damage it already carried. A missing line stop returns `None`. The journal and weights are required to resume. Keep the original teaching files yourself. The live audit stores the generated text and permits one completed report per trajectory. It temporarily reloads every visit, then restores the prior working fold.

### Inspect a decision

Each `vNNN/decision.json` records the batches, losses, candidate margins, choice, protection effects, time, and a hash of the selected adapter. `verify_homeostasis(folder)` replays the selection arithmetic and checks stored file hashes using only the base installation. That catches many changes and implementation mistakes. It does not reproduce GPU training, authenticate a malicious writer or establish generalization.

The live `audit` checks all visits on disjoint held-out prompts. It counts every answer lost after the skill enters the curriculum, even if a later update repairs it. Its minimum evidence rule requires no tracked regressions, some learned answers, and at least one new complete pair per skill or perfect final pairs on that skill. Always inspect the actual rows, sample size and guard coverage. A passing small panel cannot guarantee broad retention.

`export_research_copy(folder, new_directory)` explicitly materializes the final experimental fold in an independent BF16 checkpoint. It works with indexed original shards and does not imply a successful audit. It marks `homeostasis.json` as research only. Preserve the original. Applying BF16 rounding to a merged weight can change greedy answers, so test the new directory independently.

## Three measurements

1. **Representation.** The study fits an independent ridge reader to intermediate states from teaching prompts. It tests whether the reader can rank two opposing tokens on new prompts. The alternatives and the shared answer prefix are extra information. Decodability under that access is a diagnostic.
2. **Accessibility.** At the first differing answer token, let `a` and `b` be correct-minus-opposite logit margins on the two sides. Define `s = (a + b)/2` and `c = (a − b)/2`. Both tokens beat their opposite exactly when `s > |c|`. The weaker margin is `s − |c| = min(a,b)`. Even if `s` is positive, a common preference can still push both answers to one side.
3. **Expression.** Full-vocabulary token gaps and live, unrestricted first-line completion check whether the model actually produces the intended text. Another token can beat both alternatives. `inspect` also applies the final readout to intermediate layers, a different measurement from fitting a separate reader.

The `paired` mode adds two smooth penalties to ordinary token cross entropy. One penalizes a weak member of a pair. The second encourages separation. In code the absolute bias is smoothed by `sqrt(c² + 10⁻⁶)`. `point` uses a penalty on each token's own margin. `shuffled` rotates the second members when computing the regularizer, keeping correct token targets intact. `replay` uses ordinary cross entropy. These comparisons isolate the objective **bundle**. The point control also changes the separation term. Every method gets rehearsal and the same selection controller.

## How a proposal becomes a working state

Only the last few blocks train. The prefix is causal, frozen, cached, and checked against the complete forward pass. Each block has Evolve low-rank updates to Q, V, O, the MLP gate and the down projection. No extra recurrent layer or inference-time routing is involved.

The controller compares a quarter, half and all of a visit's optimizer steps. It also tries restoring each block in turn on the full proposal. Development scoring rewards fixed answers, complete pairs and safer margins, with extra penalties for gross losses and stronger penalties on protected tasks. It selects the best positive proposal within the norm cap or keeps the incumbent. The working rule can tolerate a loss. Independent evaluation remains essential.

A virtual proposal costs real training. It is measured before committing the working checkpoint, after the candidate optimization. Predictions of unseen interference require separate tests. The research-only `unconditional=True` control always advances to the last finite proposal, even if the development score or norm would have rejected it.

## Limits

One to 24 total named tasks, 1–128 complete pairs per task per split, at most 256 visits, 4–512 steps divisible by four, 1–6 suffix layers, rank 1–64 within the Evolve parameter limit. Per-example limits are 256 prompt plus answer tokens in training and 12 answer tokens. Audit uses up to 2,048 prompts and a 12-token first-line generation cap. The code checks normalized prompt overlap. Source-level contamination, erroneous verifiers and prior model exposure require separate review.

Budget checks are periodic. The default deadline is one hour per `fit` call. The study uses a longer ceiling. Training requests a pause below 5 GiB free disk or above 26 GiB active MLX memory. These checks do not prevent all allocation spikes. Each full-sized SmolLM3 visit stores roughly 7 MB plus a ledger, even when the weights were retained. An independent BF16 export may need another full copy of the base. All artifacts remain local.

## What happened over six sweeps?

The controller reduced late damage when lessons repeated. It still accepted changes that broke correct answers. Keep the result experimental.

The main run continued a research copy from the earlier NEXUS study. Each policy spent 3,072 optimizer steps across 48 visits. Every method rehearsed earlier skills, used the same batch schedule and evaluated the same proposal grid. The two additional “always advance” controls took the full 64 steps each time regardless of those scores. They were added after observing development rejections and before opening test results.

| Objective and selection | First sweep / 384 | Final / 384 | Final complete pairs / 192 | Initially correct answers lost |
|---|---:|---:|---:|---:|
| Starting NEXUS | 148 | 148 | 48 | 0 |
| Paired, controlled | 235 | 242 | 88 | 20 |
| Cross entropy, controlled | 222 | 242 | 79 | 24 |
| Individual margins, controlled | 233 | 238 | 83 | 22 |
| Shuffled pairing, controlled | 223 | 221 | 69 | 30 |
| Paired, always advance | 256 | 214 | 70 | 35 |
| Cross entropy, always advance | 236 | 218 | 74 | 37 |

These are live first-line completions. A complete pair requires two correct answers. The eight tasks include six controlled tasks plus balanced SST-2 and MRPC slices. The same teaching set repeats. Results also depend on learning the output format.

The paired run corrected 114 answers and lost 20, including ten recipient corrections. It went from 55 to 96 correct on 96 separate copy and addition prompts with explicit rehearsal. It gained two and lost one on 96 restricted-choice checks. Those checks cannot certify general knowledge preservation. A separate BF16 merge changed three of the 480 generated lines, reaching 243/384 and 89/192. Always re-evaluate the actual artifact.

Paired learning missed the predefined five-point gain over every controlled alternative. Its gain over cross entropy was 4.69 points on complete pairs, with an exploratory task bootstrap interval from −9.38 to +15.63 points. Only eight tasks contributed and several share structure. Across three sweeps on stock Qwen3-1.7B, cross entropy finished ahead, 204 versus 193 correct answers. On stock SmolLM3-3B, the paired run finished ahead, 243 versus 233. Changing both order and seed on continued NEXUS yielded 80 complete pairs each. These are single runs on the same panel.

For predicting a regression on a previously seen skill, the number of lost development answers was the strongest of the four tested indicators (AUROC 0.757). Counting newly crossed paired decision boundaries reached 0.677. The 369 comparisons share models, tasks and examples. They cover implemented changes under control and measure cached held-out errors. They do not establish how a rejected proposal would have performed.

Use the [study scripts](../examples/homeostasis/README.md) to reproduce the decisions and audit. A successful ledger check establishes consistency of the records. Always check actual answers on independent wordings before retaining a model.
