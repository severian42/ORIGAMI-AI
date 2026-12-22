# Relational Invariant Preservation

Can the model learn an order command and still write a cube function for a variable it has never seen? Two checks matter. Preserve a correct answer when the wording changes. Change the answer when the operator changes.

## Try it on a dense local model

~~~sh
python -m pip install ".[art]"
python examples/generative/train.py /path/to/SmolLM2-135M test-invariant --preserve invariant
origami ui
~~~

Load `test-invariant/run.json` in **Training → Open report**. Inspect the threat, the correction and the original generation on the protected paths. Exit code 2 means the final gate blocked saving. Seed 42 lost four other answers, even though every protected path survived. Supply your own separate `protect` map as in [Predictive preservation](PRESERVATION.md). Use different answers at the same position within each skill, with nearby cases that call for *different* actions. Keep separate inputs and answer changes out of training and selection.

For full-weight training, use `Preservation("invariant")` in [GenerativeTrainer.fit](GENERATION.md). Existing defaults are unchanged. For a removable adapter see [Evolve](EVOLVE.md). Its paired loss and switch are a different intervention.

## What the extra rows do

[The original forecast](PRESERVATION.md) predicts the change in token preference from a quarter step. For a threatened answer with hidden vector $h_i$, let $s_i$ select its correct token minus its strongest predicted rival, and let $b_i$ be the estimated margin shortfall with a buffer. A receiver correction $D$ requests $s_i^T D h_i$ near $b_i$.

Suppose the shortfall concerns 10 versus 11. Boosting 10 everywhere would also change a nearby sum whose correct answer is 11. Select up to six other initially correct paths in the same named family and response position, with a different target token, ranked by cosine similarity of preview states. For each, add the request $s_i^T D h_j$ near **zero**. Those rows discourage collateral movement in this decision. They preserve neither all logits nor all hidden representations.

Solve the joint ridge problem with at most 64 rows, reserving threatened rows first. With no room or eligible neighbor this reduces to the original repair. Clip the correction to the original norm budget. Test the actual proposal, repair and fallback in the staged model. The old path must still win at every token before committing. Embedding ties and changed earlier layers are reasons to verify the real forward pass. A watched path is training information. No bound on unseen answers follows from this check.

## Two-model check

The training task has 512 examples of on-call dispatch and inventory orders. All arms used the same examples, seeds, monitoring and model reads, with 32 proposed AdamW steps and selection every eight. An independent answer check scored 256 commands and 344 other responses. These include 200 earlier probes and 144 fresh prompts arranged in 48 changed-operand pairs and 24 square/cube pairs. Correct means exact stripped text with a stop. A loss counts an answer that was previously correct, even if another example improved.

Values are for seeds **42 / 73**, in that order. The watched denominators are 34 of 62 initially correct for 135M and 44 of 62 for 360M. The other-response denominators are 164 and 183 initially correct. The first row of each size computes diagnostics but always applies the full proposal. Distant uses the least similar eligible examples with the same row budget.

| Size | Policy | Commands / 256 | Watched lost | Other lost | Lost on fresh 144 | Fit + audit seconds |
|---|---|---:|---:|---:|---:|---:|
| 135M | Observe | 241 / 238 | 4 / 5 | 8 / 6 | 4 / 3 | 39.5 / 40.9 |
| 135M | Predictive | 242 / 234 | 0 / 0 | 8 / 0 | 4 / 0 | 49.3 / 50.8 |
| 135M | Invariant | 242 / 238 | 0 / 0 | 4 / 1 | 3 / 0 | 26.1 / 37.4 |
| 135M | Distant | 242 / 238 | 0 / 0 | 7 / 1 | 4 / 0 | 45.8 / 34.9 |
| 360M | Observe | 233 / 229 | 2 / 2 | 2 / 1 | 2 / 1 | 66.4 / 60.4 |
| 360M | Predictive | 60 / 64 | 0 / 0 | 0 / 1 | 0 / 1 | 73.9 / 71.5 |
| 360M | Invariant | 233 / 229 | 0 / 0 | 4 / 1 | 4 / 1 | 78.5 / 68.3 |
| 360M | Distant | 233 / 229 | 0 / 0 | 4 / 1 | 4 / 1 | 74.5 / 64.7 |

**Decision.** The 360M predictive controller skipped 24 and 26 proposals. Both sets of extra constraints kept learning moving. The nearest ranking has no demonstrated advantage. Only 135M predictive seed 73 cleared the practical requirement of zero watched and other losses, at least 80% command accuracy and within two percentage points of observe. No invariant run passed.

At baseline 135M solved both members of 0 arithmetic and 5 code pairs. For 360M those counts were 1 and 0. Invariant lost one complete pair on seed 42 at each size, zero on seed 73. Predictive lost none. The difference in lost pairs per 72 challenge pairs, predictive minus invariant, averaged −0.69 percentage points for each size. The within-family paired bootstrap interval was [−2.08, 0] points. Distant minus invariant was −0.69 points on 135M and zero on 360M. We resampled whole pairs 5,000 times after averaging the two seeds. This measures prompt variability conditional on these seeds and templates. The many zero-risk pairs make this weak evidence for preserving an intact rule. Count individual losses and intact pairs separately.

The [aggregate record](../benchmarks/invariant.json) includes gross gains, losses, checkpoint choice, path diagnostics, setup and response digests. Per arm the fit processed 17,536 positions, projected 4,386 response rows and decoded 50,896 monitor positions. Each made 97 protection passes, or 82,450 / 119,504 positions by size. Linear solves and memory copies differ. Wall times are descriptive on an M4 Max with PyTorch MPS. Setup is shared within each size. CPU development overlapped parts of the study. Equal proposal budgets do not imply identical elapsed time.

## Reproduce

~~~sh
python examples/generative/invariant_study.py /path/to/SmolLM2-135M run135 --device mps
python examples/generative/invariant_score.py run135
python examples/generative/invariant_study.py /path/to/SmolLM2-360M run360 --device mps
python examples/generative/invariant_score.py run360
~~~

Use fresh folders and keep per-example outputs private. The scorer checks matching baseline completions, work counters and reported results. It requires the two default seeds and four policies. These synthetic tasks reuse earlier panels. A better next test starts with many intact pairs per ability, then withholds entire context families and scoring rules from development.
