# Evolve · Bounded RSI for one adapter

[Developer guide](DEVELOPER_GUIDE.md) · [API reference](API.md) · [Python signatures](SYMBOLS.md)

**Bounded recursive self-improvement** lets the model reuse its own checked answers for training. Here you control one adapter directly. For multiple skills, start with [LearningRuntime](RUNTIME.md). The two workflows use different lesson formats. [See the paired experiment](#what-happened).

**Which entry point?** [RSI](RSI.md) runs the whole Evolve workflow and writes the decision, cost breakdown and verification manifest. Use `Evolve` directly when you need to control the individual stages. [Try an executable checker with Git](../examples/git_rules/README.md) or [compare a successful and a refused update](../README.md#does-recursive-practice-help).

[Preview verified corrections](PREDICTIVE_LEARNING.md) · [Choose what to verify](DECISION_GUIDE.md)

[Adaptive rehearsal](REHEARSAL.md) keeps both sides of a verified contrast together. It is optional and requires paired lessons. You can separately constrain adapter size after each optimizer step with `--step-projection`.

[Add unsupported examples, paired training, per-class thresholds and private prediction replay](REVIEW.md).

A tiny language model needs to turn an incident into a short action. It must react to the current severity, even when the previous severity is different. The same model still has to copy ticket numbers, complete Python functions and answer older questions.

**Start with Training → Evolve** in `origami ui`. Open the incident example, choose **Force adapter on**, then switch to inventory. The replay demonstrates both a success and a veto. It runs offline with the base install.

| Step | What the model gets | What can change |
|---|---|---|
| Discover | A request, then optional demonstrations and bounded retries | A trusted checker admits correct completions for screening |
| Screen | Response probability, repetition and hidden states relative to independent examples | Update a practice archive. Never treat a low residual as evidence of correctness |
| Practice | Accepted attempts, optional verified teaching pairs and protected rehearsal | Train removable low-rank weights while freezing the base |
| Promote | A separate validation set and explicit limits | Retain or reverse this round. Correct attempts can still be used later |
| Audit | Fresh prompts, the original model, the routed model and optionally the same adapter always on | Permit or block export. No second attempt on these prompts in this session |
| Deploy | A trusted local report, a matching base and a small tensor file | Use a prompt switch or explicitly request the original model |

## Learn from an answer the student missed

[Decision-guided learning](DECISION_GUIDE.md) asks for an independent label when two prompts refer to the same case with opposite option order. The guide spends a fixed review budget, checks both answers and adds confirmed pairs to practice. Start with student uncertainty, then measure whether an extra D1 read improves held-out results. This Python option is separate from the selective serving queue.

## First run from PyPI

~~~sh
python -m pip install -U "origami-local[evolve]"
origami evolve run --model smollm2-135m --download --out origami-runs/alerts
~~~

Open `origami-runs/alerts/index.html` in a browser. This runs the paired lesson and checks new contexts. On a pass use `skill.safetensors` with the [installed CLI or Python loader](../README.md#use-it-in-python). To use your own data see [Prepare a lesson](LESSONS.md). The optional source workflow below names its adapter `alerts.safetensors` and includes a separate verification process.

## Run a complete example

Use a fresh environment, this checkout and a local **dense** Hugging Face SmolLM2-135M base folder with tokenizer files and safetensors. No model download, hosted inference, real messages or execution of generated code is involved. Use a new output directory for each training run.

~~~sh
python -m pip install ".[art]"
python examples/generative/evolve_alerts.py /path/to/SmolLM2-135M trial --lessons --save-answers
python examples/generative/evolve_alerts.py /path/to/SmolLM2-135M trial --lessons --check
origami ui
~~~

The first command after installation trains and writes `trial/report.json`. Open that report in Training. Exit code 2 means a completed but blocked audit. Only passing runs export `alerts.safetensors`. The optional private answers allow a separate reload check with a different adapter initialization. Keep them local. The check also tests eight demonstrations directly in the original prompt. Use matching `--lessons` flags on both commands. The [notebook](../examples/generative/Evolve.ipynb) walks through the API.

~~~python
from origami.evolve import load_verified

prompts = [
    "Alert 92 on mail.\nSeverity: HIGH\nAction:",
    "Alert 92 on mail.\nSeverity: LOW\nAction:",
]
with load_verified("/path/to/SmolLM2-135M", "trial/alerts.safetensors",
                   "trial/report.json") as model:
    print(model.route(prompts))                       # False selects the base
    print(model.generate(prompts, original=True))
    print(model.generate(prompts))                    # None means no stop in budget
~~~

Use trusted local artifacts. The loader checks a passing report, settings, tensor names, base fingerprint, dimensions, finiteness and content digest. These checks detect mismatches. Anyone who can replace both report and adapter can fabricate claims. Validate on your own receiver and hardware before relying on one. A fold contains both float32 LoRA factors and any scope vector. It is specific to Evolve and its local checkpoint. Do not merge it into base weights if you rely on routing.

## Bring a real task

Pick something your application can verify independently, such as a migration that preserves argument names and passes a separate parser, or a valid structured response backed by known facts. Compare prompting and a simple rule before spending training time. The toy incident policy itself is trivial to implement with an if statement.

~~~python
from origami import Evolve, EvolveConfig

config = EvolveConfig(scoped=True, policy="replay", tokens=32, stop="line")
with Evolve(local_checkpoint, config=config) as model:
    run = model.fit(
        questions, validation, verify=trusted_checker,
        anchors=old_pairs, calibration=reference_answers,
        scaffold=worked_examples, lessons=verified_pairs,
    )
    report = model.audit(untouched_test)
    model.save_report("report.json")
    if report["accepted"]:
        model.export("skill.safetensors")
    else:
        print(report["reasons"])
~~~

- **Questions** are 1–1,024 unique raw prompt strings. Format chat turns yourself. The trusted Python checker takes the exact prompt and stripped completion and returns a boolean. It can be called repeatedly. Keep it deterministic and free of side effects. `origami.evolve.numeric_answer` parses a single explicit decimal or an unambiguous final answer line. Never run untrusted generated code in the trainer.
- **Records** use `{"prompt":"Alarm 1. HIGH\nAction:","answer":" page now","pair":"a"}`. Include intended leading whitespace. A pair consists of exactly two records with different answers. Anchors are 6–128 old skill pairs. Optional lessons are up to 128 separately verified new pairs, with even training batches. They are explicit supervision. The demo uses the same eight lessons in the retry prefix. With `candidates=0` only the lessons supply target gradients. Discovery prompts still set the switch.
- **Calibration** takes 12–256 separate valid response records from the target domain. Absent these, Evolve uses anchors and can reject valid completions from a different domain. A shared scaffold is text for retries only. All declared splits reject duplicate normalized or token-identical prompts. Check near-duplicates, implicit answers in the prefix, shared templates and verifier access yourself.
- **Validation** and **test** each map `target` and 1–15 named older skills to lists of up to 1,024 records per skill. Supply counterfactual target pairs. By default a passing audit needs a strict gain, at least 80% target accuracy, 70% fully correct target pairs, a correct baseline in each old skill, no lost old answers and a promoted branch. The session seals even on an audit error. Tune on validation only.
- **Costs** are bounded by configuration. Start small. The example uses 48 discovery requests, 16 calibration cases, 44 old training responses, 24 target and 48 protected validation responses, at most three candidates per request and three rounds of 24 steps. Evolve supports the dense PyTorch decoder interface on CPU, MPS or CUDA. The local studies used MPS. The [native MLX path](APPLE.md) also supports quantized LFM3 text checkpoints. The default weight guard is 4 GB, context at most 1,024 tokens, and cached teacher distributions at most 512 MB. Total working memory can be larger. Reduce batch size for longer outputs.

For exact labels in JSON use [evolve_local.py](../examples/generative/evolve_local.py) with `--data lesson.json`. Supply `discover` as records with prompt and answer, plus `anchors`, `validation`, `test` and optionally `calibration`, `lessons`, `scaffold` and `settings`. The CLI uses exact stripped-text equality for discovery. It saves the accepted fold as `orders.safetensors`. Keep runs separate.

## What changes inside the receiver

The first attempt is greedy. An optional second attempt includes worked examples. Further attempts sample from the 40 most likely tokens at temperature 0.75. Only unresolved requests retry. Repetition, implausible response probability and outlying response states can stop a verified answer from entering practice. A stop fused with other answer text in one token is excluded from training.

The geometric filter pools assistant states excluding the stop, normalizes each vector and fits a centered subspace on two thirds of the reference rows. It estimates residual mean and spread on the rest. The cutoff of 4.5 standard deviations is a heuristic. Re-reading these fixed examples after a promotion avoids comparing a changed model with stale coordinates. A recorded rescue means the original filter would have rejected this same completion. It does not establish a causal gain in test accuracy.

The final four blocks receive rank-8 updates $2BA$ on query, value, attention output, gate and down projections. The base stays frozen. In the default legacy sampler, practice favors cases recovered on retries. With this sampler the paired lesson option reserves half of a batch of eight for labeled examples when the archive is nonempty, otherwise all eight. Each step also rehearses an old pair. Both policies use target cross-entropy, 0.1 times old answer cross-entropy and 0.4 times teacher-to-student KL. The invariant policy adds a receiver-specific penalty.

At the first position where two old answers differ, let $a,b$ be the changes in the same logit difference $z_u-z_v$ on the two prompts relative to the frozen base. The extra loss is

$$0.2\left[ ((a-b)/2)^2 + 0.25((a+b)/2)^2 \right].$$

It penalizes changes in sensitivity to the relation and, more weakly, shared bias. Training measures these effects with the adapter on. The scope switch uses a separate ridge discriminator on normalized sums of frozen prompt embeddings from at most 256 discovery prompts and the training anchors. It holds one decision throughout generation. Out-of-scope inputs can still activate it. The switch cannot guarantee that unrelated behavior is unchanged.

A round needs a strict target validation gain, no fall in complete target pairs, no originally correct protected answer lost, at most 20% relative increase in reference perplexity and an effective update norm at most 4% of the affected base weights' joint norm. These gates apply to validation. Export uses a different audit. A failed gate leaves the original checkpoint untouched.

## What happened

The [complete aggregate record](../benchmarks/evolve.json) covers **15 runs** on dense SmolLM2-135M with PyTorch MPS. Each cell shows **seed 42 / seed 73**. Older prompts include some reused synthetic checks. The renewed alert panel uses unseen template wording and identifiers, a misleading prior severity or an intervening region line. This is transfer within a narrow task. Anyone can solve the underlying policy exactly without an LLM.

| New alert contexts | Validation / 24 | Test / 128 | Both right / 64 | Old losses routed / 114 | Old losses forced / 114 | Seconds |
|---|---|---|---|---|---|---|
| Eight examples in prompt | — | 64 / 64 | 0 / 0 | — | — | See record |
| Paired lessons only, invariant | 24 / 24 | 115 / 73 | 51 / 20 | 0 / 0 | 14 / 45 | 25.4 / 26.0 |
| Lessons + search, replay | 24 / 24 | 128 / 128 | 64 / 64 | 0 / 0 | 16 / 29 | 32.7 / 34.3 |
| Lessons + search, invariant | 24 / 24 | 128 / 128 | 64 / 64 | 0 / 0 | 16 / 25 | 30.8 / 35.4 |

The original model scored 0/128 without demonstrations. Every trained branch above used the same eight verified teaching examples and 72 AdamW updates. Only the two search rows also used screened completions from 48 practice prompts. With the paired penalty, search cost 252 / 236 generated attempts, roughly 5 / 9 additional seconds over lessons alone. Times include setup, fit and audit, excluding the separate reload and prompting check. Work counts include failed attempts. The direct prompt baseline only decodes the target test, with a longer input. **These are equal update counts, with different total compute.** The demo is faster for one test batch. Training cost might amortize over repeated requests, which we did not measure.

The switch routed every new alert and bypassed all 144 older prompts, of which 114 were correct at baseline. This includes preserving 15 originally correct complete ticket pairs. Forcing the same invariant adapter on everything lost 16 / 25 answers. Routing is the supported explanation for zero losses. The replay arm kept the same number of answers with routing. The paired penalty did not consistently beat it without routing. The clearest practical result is that identical validation scores concealed large differences on new prompts.

### Failures and controls

| Earlier panel | Policy | Test / 128 | Both right / 64 | Old losses routed | Old losses forced | Export |
|---|---|---|---|---|---|---|
| Inventory | Eight examples in prompt | 94 / 94 | 30 / 30 | — | — | — |
| Inventory | Search + replay | 67 / 67 | 10 / 11 | 1 / 1 | 7 / 6 | No / No |
| Inventory | Search + invariant | 65 / 67 | 13 / 11 | 1 / 1 | 6 / 5 | No / No |
| Original alerts | Eight examples in prompt | 64 / 64 | 0 / 0 | — | — | — |
| Original alerts | Search + replay | 64 / 128 | 0 / 64 | 0 / 0 | 44 / 3 | No / Yes |
| Original alerts | Search + invariant | 64 / 128 | 0 / 64 | 0 / 0 | 39 / 18 | No / Yes |

In these earlier panels demonstrations were available on retries, with no labeled target gradients from the demonstrations. Inventory used 24 old training examples, the original switch cutoff and a fixed reference. It lost one of 118 previously correct answers and never cleared the target gates. A reference made of unrelated arithmetic and coding examples had already rejected correct commands in development. Separate inventory calibration helped initially, but after promotion the fixed reference rejected every verified continuation in rounds two and three.

For alerts we refreshed the same calibration examples after promotions, tightened the switch threshold and expanded old training coverage to include country and ticket examples. In seed 42 the filter rejected all 48 verified responses in round one. Training started with one response in round two. A fixed-reference control on this same seed also scored 64/128 with zero complete pairs. Refresh admitted 24 traces in the last round that a stale reference rejected, without lifting the final score. Seed 73 started with 26 accepted responses. The two policies both learned the rule and routed around all 130 originally correct answers. The cases and safeguards differ across panels. Use within-panel comparisons for attribution.

All seven passed adapters were 939,980 bytes each. A separate process reinitialized each adapter with another seed, reloaded its factors and matched the saved base and adapted greedy completions on all 272 prompts per run. The remaining eight runs exported no fold. Two seeds, related templates and a deterministic checker cannot establish broad self-improvement. Start with a simple prompt and verified paired lessons. Add search when independent examples justify its cost. Keep the forced-on check.

### Reproduce the comparisons

Use the complete example above with each seed. Add `--policy replay` for the ablation or `--only` with `--lessons` to train only on the paired demonstrations. Omit `--lessons` from training and checking for the original alert panel. Add `--fixed` to training for the original seed 42 calibration control. For inventory use these commands. A blocked training run still writes its report and requested private answers.

~~~sh
python examples/generative/evolve_local.py /path/to/SmolLM2-135M inventory --fixed-reference --seed 42 --save-answers
python examples/generative/evolve_check.py /path/to/SmolLM2-135M inventory
python examples/generative/verify_evolve.py inventory inventory
python examples/generative/verify_evolve.py transfer trial
~~~

The recount script reads privately saved completions and checks reported counts against the task definitions. Pass multiple folders from the same experiment to check that the base predictions match. Aggregate reports contain skill names and settings. Review them before sharing.
