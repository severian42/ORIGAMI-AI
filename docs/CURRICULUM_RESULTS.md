# Does teaching a hidden relation improve composition?

[Use the curriculum](CURRICULUM.md) · [Build the cases](../examples/curriculum/prepare.py) · [Trace the sources](../examples/curriculum/audit_sources.py) · [Recount the trial](../examples/curriculum/report.py)

**We changed the measured geometry, but did not demonstrate better composition.** On Qwen3, every full training recipe failed the strict paired test. On SmolLM3, ordinary staged training solved 4 of 320 pair attempts and hidden supervision solved 1. SmolLM3 did get more individual answers right on the separate noisy sample with the intrinsic loss, 87 of 600 versus 78 of 600. The gains did not carry over to complete pairs. The new method remains experimental.

## The experiment

A question gives the position of one agent relative to another. The model has to combine those facts. If A is east of B and B is north of C, A is northeast of C. In the paired question the second fact changes. Getting both right requires responding to the change.

- **Source.** [StepGame](https://ojs.aaai.org/index.php/AAAI/article/view/21383) is a synthetic public spatial reasoning task. We used [this pinned revision](https://huggingface.co/datasets/michaelszx/StepGame/tree/6d859381dfd518cae3f073b268aaa323bf4dcf04). A second script checked 1,456 uses of single-edge sentences against their original questions, restored the substitutions, recomputed the directions, and checked the 300 original public examples. This checks the transformation. A source annotation can still be wrong.
- **Teaching.** Use single-relation sentences from the train split, rename entities, randomize sentence order, and build paths. The 256 teaching prompts cover 128 single moves and 128 two-move chains. Labels are one-token keypad digits in a fixed instruction. The nine classes include overlap. Neither path annotations nor the number of steps appear as extra prompt fields.
- **Separation.** Of 36 possible unordered pairs of nonzero moves, reserve 20 for training, eight for development and eight for evaluation. The two-hop test uses both orders of all eight held-out combinations. Each adjacent pair in a three-hop test path belongs to the held-out set. No three-hop training examples. Source row IDs are disjoint between panels. Reusing a story template is allowed. Neither pretraining exposure nor template familiarity is ruled out.
- **Selection.** Fit eight methods on seed 33 at 0.00012 and 0.0004. Pick each method's rate by complete pairs on 96 development questions, then individual hits, then lower rate. Pick the primary rival among shuffled, staged, output and identity controls on the same rule with listed order for residual ties. Freeze the choices and refit at seeds 89 and 97. The two path-supervised comparisons were added before any development scoring. All methods got the same rate grid.
- **Training budget.** For each fit, use three passes of 256 prompts, 48 AdamW steps, 16 examples per batch, rank 8 adapters at the last two decoder blocks, the same protected-anchor rehearsal and step projection. Qwen3 has 442,368 trainable parameters and SmolLM3 has 589,824. Grouped ordinary training is a strong control for the effect of order. Every staged arm sees identical batches and padded positions within a seed. Shuffle uses the same examples and updates with different padding. The geometry multiplier was fixed at 2. MLX reuses the frozen prefix, with bitwise checks against direct calls. Equal updates do not imply identical elapsed time or FLOPs.
- **Primary outcome.** Both answers correct in the same pair. Use greedy first-token predictions over the full vocabulary for 80 new two-hop and 80 new three-hop pairs. Each pair counts once after averaging seeds. Require at least +2 percentage points and a positive lower endpoint of a paired 95% bootstrap interval on both backbones, with no loss against the development rival on the public panel. Resample 10,000 times within depth, with a separate first-edge sensitivity analysis. Intervals condition on the observed scenarios and two seeds. No claim about independent populations of models.
- **Public check.** Separately draw 100 original noisy test questions per published `k_hop` stratum 1, 2 and 3, excluding exact duplicates. Those strata are upper bounds on path length. Keep original answers, distractors and wording. The keypad wrapper and sampled subset make these local comparisons, unsuitable as leaderboard scores.

## Raw answers before any gate

The same 160 paired scenarios and 300 public questions were used at both seeds. Counts sum the two runs to avoid fractional cases. For comparison the single frozen result is repeated. These are **160 independent scenario pairs at most**, with repeated templates and just eight possible first steps.

| Training | Qwen both | Qwen items | Qwen public | Smol both | Smol items | Smol public |
|---|---|---|---|---|---|---|
| Original | 2/320 | 98/640 | 74/600 | 0/320 | 0/640 | 0/600 |
| Shuffled ordinary | 0/320 | 43/640 | 64/600 | 3/320 | 78/640 | 83/600 |
| Staged ordinary | 0/320 | 51/640 | 64/600 | 4/320 | 80/640 | 78/600 |
| Output | 0/320 | 56/640 | 66/600 | 2/320 | 84/640 | 75/600 |
| Identity | 0/320 | 53/640 | 64/600 | 1/320 | 74/640 | 85/600 |
| Scrambled | 0/320 | 52/640 | 66/600 | 4/320 | 92/640 | 75/600 |
| Intrinsic | 0/320 | 56/640 | 63/600 | 1/320 | 75/640 | 87/600 |
| Path output | 0/320 | 53/640 | 63/600 | 4/320 | 71/640 | 80/600 |
| Path | 0/320 | 56/640 | 68/600 | 1/320 | 75/640 | 80/600 |
| Intrinsic, early only | 1/320 | 67/640 | 69/600 | 2/320 | 53/640 | 62/600 |
| Intrinsic, last only | 1/320 | 88/640 | 69/600 | 6/320 | 100/640 | 71/600 |
| Path, early only | 0/320 | 60/640 | 69/600 | 2/320 | 60/640 | 64/600 |
| Path, last only | 1/320 | 86/640 | 67/600 | 7/320 | 97/640 | 70/600 |

`Intrinsic` uses verified answer coordinates. `Path` uses the complete displacement before reducing it to a direction. `Output` and `path output` use the same respective targets at the answer scores. `Identity` uses ordinary one-hot class membership. The scrambled control keeps labels intact and applies a fixed non-geometric permutation to the teaching vectors. Every arm includes the answer loss.

- **Qwen3.** The development-selected rival was output alignment. It solved 1 of 48 development pairs. All eight full methods solved 0 of 160 final pairs on both seeds. A paired bootstrap difference of zero here is a floor effect. It cannot demonstrate equivalence. The frozen model solved one pair. The failure was substantive. On seed 97 the intrinsic branch emitted 8 (“above”) for 138 of 160 held two-hop questions. The class 8 was the most common teaching label (42/256) and was absent from this two-hop panel by construction. The task therefore stresses answer-prior shift as well as composition. The separate public panel includes that class.
- **SmolLM3.** None of the training recipes solved a complete development pair. Staged training won the tie on item hits and method order. It solved 4 then 0 final pairs. Intrinsic solved 1 then 0. The mean gap was −0.94 points (paired scenario interval −2.19 to 0.00, eight first-edge clusters −1.88 to −0.31). Full displacement solved 0 then 1. The sampled noisy panel was the one encouraging contrast. Intrinsic achieved 14.5% against 13.0% staged. Identity alone achieved 14.2%. Those figures cannot identify a unique advantage. The frozen reference started 695 of 700 prompts with “To” and five with “The”. The zero on that row reflects the strict output contract.
- **Removing a block’s update.** Hold the fit fixed and return either adapter block to its original zero effect. On SmolLM3 the path branch solved 1 pair in total with both blocks and 7 with only the last active. The latter also lost public items. This localizes a possible interaction for investigation. It does not test training only the last block or warrant deploying the ablated adapter.

All selected rates were 0.0004 except the scrambled SmolLM3 control at 0.00012. Development selection was weak. A single shuffled-label control cannot serve as a null distribution.

## Did the model organize the information differently?

We measured the residual at the last prompt token entering the final block. The same measurement goes into the training loss. The table below uses fresh compound prompts. The readout is a separate centered linear ridge probe trained on **80 new single-step prompts only**, then rounded to the nearest keypad point. The negative control permutes its primitive targets. This tests whether that specific receiver can reuse single-step information. A high similarity score cannot establish that the decoder uses it.

| Training | Qwen alignment | Qwen probe | Qwen shuffled | Smol alignment | Smol probe | Smol shuffled |
|---|---|---|---|---|---|---|
| Original | 0.0256 | 7.8% | 10.0% | 0.0285 | 8.4% | 10.6% |
| Shuffled ordinary | 0.0265 | 8.1% | 10.0% | 0.0283 | 8.6% | 10.2% |
| Staged ordinary | 0.0266 | 8.1% | 10.0% | 0.0284 | 8.4% | 11.1% |
| Output | 0.0258 | 7.3% | 10.0% | 0.0277 | 8.6% | 10.9% |
| Identity | 0.0278 | 7.7% | 11.6% | 0.0280 | 8.0% | 11.1% |
| Scrambled | 0.0256 | 8.3% | 10.8% | 0.0279 | 8.8% | 10.5% |
| Intrinsic | 0.0288 | 8.3% | 10.8% | 0.0293 | 7.8% | 11.4% |
| Path output | 0.0260 | 7.2% | 9.8% | 0.0283 | 8.6% | 10.8% |
| Path | 0.0304 | 9.1% | 11.7% | 0.0294 | 8.3% | 10.8% |

The hidden path objective produced the highest direction alignment in both models, although the differences were small. The intrinsic and path adapters changed the measured residual by roughly 14–20% of its original Frobenius norm across the 400 single and compound prompts. None of the true primitive readouts beat its shuffled control. A separate exploratory readout on adapted-minus-original residuals also failed to reveal a consistent path advantage. The measurements show a change in representation. They do not identify a reusable composition rule.

A gradient test with a tiny causal transformer isolates the hidden penalty. It changes the penultimate block’s adapter gradient, leaves the final block outside that gradient path and cannot see the later answer tokens. [Regression tests](../tests/test_curriculum.py) also exercise a known positive example, negative inputs, coverage, audit checks and native backend parity.

## Did a preference for one answer hide useful information?

This **post-hoc diagnostic** was designed after seeing Qwen3’s failure. We retained all primary scores. We captured all nine logits from the same frozen trial weights without refitting. Two receivers ask different questions.

1. **Assign** gives a diagnostic the two true possible answers. It tests whether assigning them to their correct prompts scores higher than swapping them. The sum of the two correct logits minus the sum of the swapped logits cancels any constant preference for a digit. Ties count half. Chance under random assignment is 50%. This uses privileged information and is unsuitable as an inference strategy.
2. **Centered** subtracts each digit’s mean logit on the 96 development prompts without using labels. It then chooses among nine digits. This changes both calibration and the vocabulary constraint. Compare its results with the same nine-way restriction alone. **Lost** counts previously correct old-skill completions lost across both runs, out of 192 attempts.

| Training | Qwen assign | Centered pairs | Centered public | Lost | Smol assign | Centered pairs | Centered public | Lost |
|---|---|---|---|---|---|---|---|---|
| Original | 48.4% | 0/320 | 68/600 | 0 | 45.3% | 2/320 | 72/600 | 0 |
| Shuffled ordinary | 51.1% | 5/320 | 63/600 | 0 | 46.7% | 5/320 | 78/600 | 1 |
| Staged ordinary | 48.8% | 1/320 | 70/600 | 0 | 44.7% | 2/320 | 80/600 | 0 |
| Output | 50.0% | 3/320 | 68/600 | 0 | 47.0% | 3/320 | 75/600 | 0 |
| Identity | 49.2% | 4/320 | 76/600 | 0 | 44.7% | 1/320 | 84/600 | 1 |
| Scrambled | 46.9% | 2/320 | 71/600 | 0 | 45.5% | 3/320 | 76/600 | 0 |
| Intrinsic | 50.6% | 4/320 | 65/600 | 0 | 45.3% | 4/320 | 76/600 | 1 |
| Path output | 50.2% | 4/320 | 58/600 | 0 | 48.0% | 4/320 | 75/600 | 0 |
| Path | 50.2% | 4/320 | 72/600 | 0 | 45.3% | 1/320 | 77/600 | 2 |

The second pass matched every original first-token decision on the 700 evaluation prompts across the 17 full states per model. The assignment gap for intrinsic versus its selected rival was +0.63 points on each model (Qwen3 paired interval −2.97 to +4.22, SmolLM3 −3.28 to +4.69). Centering did not rescue composition. Restricting the original SmolLM3 to digits alone yielded 38/300 public hits, already close to the trained models. Some of the apparent improvement over the frozen reference is answer formatting.

**Template sensitivity.** The shared prompt used a fixed keypad instruction, manual role delimiters and an empty thinking prefix. SmolLM3’s native template includes a metadata header and a different newline convention. A separate replay with the checkpoint's native template and thinking disabled yielded 0/300 digit starts and 0/300 correct public answers on frozen SmolLM3. Without retraining, the two seeds together gave 92/600 correct for staged, 90/600 for intrinsic and 90/600 for path. This is an inference sensitivity check. It cannot estimate the result of training under that template.

**Underfitting.** On the 256 teaching prompts themselves, the intrinsic adapters answered 56 and 47 correctly for Qwen3, and 64 and 60 for SmolLM3. The staged controls scored 59 and 51, then 66 and 58. The experiment tested a small frozen-backbone adaptation budget. It cannot distinguish a failure to learn the component relations from a failure to compose mastered skills.

**Protection.** On 96 short starter completions we additionally required every reference token to be the full-vocabulary greedy winner under its true prefix. This is equivalent to a greedy prefix match by induction. Stopping was unchecked. Qwen3 matched 86 complete answer prefixes before training and 87 after the intrinsic update on each seed with no losses. SmolLM3 matched 76 before, then 75 and 76. One coding answer regressed on seed 89. Path supervision lost one coding answer on seed 89 and one knowledge answer on seed 97. Staged training lost none. These probes are small fixtures, not a forgetting benchmark.

**Next decision.** Keep ordinary training as the default. First require reliable mastery of single moves on fresh paraphrases and balanced output labels. Then lock that starting point and compare composition teaching with the same headroom, including controls for working at earlier layers. Until then, these data do not warrant selecting on internal similarity.

## Cost and scope

On one Apple M4 Max, the 32 fits per model plus development and final scoring took approximately 415 seconds for Qwen3 and 741 seconds for SmolLM3. Each had 43 checks of the shared-prefix implementation against ordinary model calls. These are sums of measured phase times, including setup and model loading, excluding compilation of cases, test engineering, process startup and an import failure before scoring. The score and retention replays added 86 and 149 seconds, plus 49 seconds for the native SmolLM3 template. The machine was shared with lightweight development and CPU checks. Do not read this as a throughput comparison.

The original objective was locked before development scoring. The raw study calls the actual Evolve optimizer with shared frozen prefix states and inspects all trial adapters. It intentionally bypasses promotion. These first-token scores say nothing about stop behavior, general capability retention or permission to ship an adapter. The 96 short starter checks include 32 calculations whose first target token is a space on Qwen3. Passing that check cannot certify arithmetic. No adapter was released.

## Reproduce locally

Use a matching checkout with `python -m pip install ".[apple]"` on Apple Silicon and the unquantized [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) and [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1) snapshots. Set `MODEL` to the directory for the chosen `ARCH`. Use a new output directory for each model. The two CPU reports depend on NumPy and the base package only.

~~~sh
EX=examples/curriculum
python "$EX/prepare.py" raw cases --download
python "$EX/audit_sources.py" raw cases
ARCH=q3  # or s3
OUT=study-$ARCH
for PHASE in fit select test; do
  python "$EX/curriculum_run.py" "$MODEL" cases "$OUT" --arch "$ARCH" --phase "$PHASE" || exit 1
done
python "$EX/report.py" "$OUT" cases
python "$EX/margins.py" "$MODEL" cases "$OUT" --arch "$ARCH"
python "$EX/contrast.py" "$OUT" cases
# SmolLM3 only, optional native-template diagnostic
if [ "$ARCH" = s3 ]; then python "$EX/native.py" "$MODEL" cases "$OUT"; fi
~~~

`select` includes the extra development fits for the two path arms. Data, hidden activations, predictions, trial weights, logs and hashes stay local. Hashes help detect accidental changes. They cannot prove independent authorship or correct labels. Use [the gated workflow](CURRICULUM.md) to evaluate deployment separately.
