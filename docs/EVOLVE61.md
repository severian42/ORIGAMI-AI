# Evolve 6.1 | What should the next skill inherit?

Your dispatch model learned that A means “open” and B means “close.” Another team uses the same ticketing system with the codes reversed. Copying a good adapter might save time. It could also teach a systematic mistake.

**Predictive inheritance** lets Evolve try four starts before committing the rest of the training budget. It observes the new receiver’s response to labeled examples, discards the trials, then trains one branch. This is an experimental option for local continual jobs.

[Measured results](EVOLVE61_RESULTS.md) · [Controlled experiment](../examples/inheritance61/README.md) · [Bring your own lessons, checkers and history](EVOLVE60.md)

## Try two lessons

From this checkout, use Python 3.12 and a compatible local checkpoint with a tokenizer. Choose one backend.

~~~sh
python -m pip install '.[apple]'    # Apple MLX
# python -m pip install '.[hf]'     # Hugging Face / PyTorch

origami job init tickets.json --continual --inheritance predictive
origami job inspect tickets.json
MODEL=/path/to/local/checkpoint
origami job check tickets.json --model "$MODEL" --out private-tickets
origami job ui tickets.json --model "$MODEL" --out private-tickets
~~~

Click **Teach next** once per skill. Look under **What changed the decision?** to compare trials. **Finish final audit** opens the separate qualification cases. You can also run without Workbench.

~~~sh
origami job run tickets.json --model "$MODEL" --out private-tickets
origami job verify tickets.json --out private-tickets
~~~

The starter deliberately reverses the mapping on the second task. It tests the workflow. A model that fails to learn the first skill can legitimately show no eligible parent and no trial scores. An exit code of 2 indicates that no route qualified. Read the per-skill reasons even on a partial success. Keep the run folder private.

## Use your own data

Supply a sequence of independently verified skills with [the schema 2 split contract](EVOLVE60.md). Place each contrasting pair next to each other. Use the same group identifier for the two members and unique identifiers across scenarios. Keep repeated customers or templates within one split. For example, pair a refund request with a request to cancel the refund. The answer must change. Rephrasings with the same answer belong in review scenarios.

~~~python
from origami import EvolveJob

# Start from the editable CLI example, or a schema 2 JSON job of your own.
job = EvolveJob.from_json("tickets.json")
job.run("/path/to/local/checkpoint", out="my-private-run")
report = job.report("my-private-run")
for skill in report["skills"]:
    print(skill["name"], skill["parent"], skill["carry"], skill["method"])
    forecast = skill["forecast"]
    if forecast:
        print(forecast["rule"], forecast["scores"], forecast["seconds"])
        for start, evidence in forecast["trials"].items():
            print(start, evidence["signal"], evidence["bias"], evidence["weakest"])
    print(skill["reasons"])
~~~

For a data stream use `EvolveJob.continual(rows, kinds=kinds, settings=...)`. Set `mode="adaptive"`, `inheritance="predictive"`, `rounds=4`, `steps=10` in the settings dictionary. Set `review_budget=0` if you have no probe groups. With one skill, import compatible approved training history using `job.run(..., prior="private-history")` or `--prior`. The [archive procedure](EVOLVE60.md) excludes rejected branches. Inside an unfinished sequence a parent is a development candidate, still subject to the final audit.

## Read a decision

- **Parent** is the most recent eligible nonzero adapter on this track. Its development accuracy and complete-pair accuracy must pass the configured thresholds. Its presence alone does not imply reuse.
- **Carry** says what this branch took from it. Weights means LoRA parameters only. Examples means one verified teaching pair from that parent. Base LLM weights stay frozen. No optimizer state is inherited.
- **Method** is what won the later comparison against the unchanged model, a four-example prompt and a frozen ridge readout. `full` denotes the configured training branch, including when it started fresh.
- **Approved** identifies routes that passed qualification. Deployment remains explicit. Forced use outside a route can damage other skills. Check forced losses and configure `max_forced_loss` for your risk tolerance.

| Adaptive setting | LoRA start | Reference pair |
| --- | --- | --- |
| `reset` → neither | Fresh | Current |
| `examples` | Fresh | Latest eligible parent |
| `weights` | Latest eligible parent | Current |
| `recent` → both | Latest eligible parent | Latest eligible parent |
| `predictive` | Trial winner | Trial winner |
| `pilot_ce` | Same trials, ranked by token loss | Same winning trial |

The reference pair contributes a supervised loss, a distribution preservation term and a margin drift penalty in the invariant trainer. Without a parent the learner uses its own teaching pair. Replacing that pair changes the source of regularization. No extra replay dataset is assumed. The original `replay` policy picks a geometrically matched parent. The new `examples` option holds the parent fixed across all four choices. Existing CLI defaults and the older benchmark menu remain available.

## What is measured?

Split only teaching pairs, holding out half rounded down, up to four pairs. Use two identical seeded mini-batch draws across all starts, with a new optimizer each time. Each trial receives a fresh copy of its starting state. The two fresh-reference trials use the first pair in the shuffled fit subset. Main training regains the entire teaching set and uses the first original pair for a current reference. Practice generation, review probes and dev selection happen later. The trial is a short approximation to that longer process.

For a pair whose answers first differ at tokens A and B, read both answers at the shared prefix. Let `a` be log odds of A over B on the first prompt and `b` be log odds of B over A on the second. The weaker side obeys the exact identity

~~~text
response = (a + b) / 2
bias     = |a - b| / 2
min(a,b) = response - bias
~~~

If the model always prefers A, its apparent confidence can hide failure on B. For example, margins 4 and −4 give response 0 and bias 4. Margins 2 and 2 give response 2 and bias 0. The identity holds per pair. It lets us measure the receiver’s use of the distinction at the token where it matters. For unrelated prompts the bias can also reflect unequal difficulty.

The predictive score averages the following quantity across held-out teaching pairs. Lower is better.

~~~text
(mean_token_NLL_1 + mean_token_NLL_2) / 2 + 0.5 × log(1 + exp(−min(a,b)))
~~~

Token loss is teacher-forced and includes the stop sequence. The contrast term uses only the first divergent token. The coefficient is a fixed hypothesis. The score has no interpretation as a probability of future success. The `pilot_ce` control drops just that last term. Workbench shows the mean response, bias and weaker margin separately. Apply the nonlinear penalty before averaging.

### Does it know the answer or just the format?

Workbench shows token loss (`nll`) and choice loss (`conditional_nll`). For correct-versus-alternative log odds `m`, the latter averages `log(1 + exp(−m))` per decision. It measures which alternative the receiver prefers if it must emit one of those two tokens. A trial can learn to produce perfectly formatted answers and get worse at choosing between them. The losses use different denominators. Compare each across starts separately. Choice loss is diagnostic only. See the [observed example](EVOLVE61_RESULTS.md).

## Bounds and verification

- Each eligible decision spends eight updates and reserves one whole round. Four rounds of ten allow 38 updates including trials. A missing parent costs zero trials and leaves 40 updates. At least two rounds and ten steps per round are required. A larger step count reserves more unused capacity. The job also checks its elapsed time allowance.
- Trials exceeding the relative norm bound are excluded. Ties favor neither, examples, weights, then both. If all four exceed the bound, the forecast records abstention and trains from fresh initialization. Invalid measurements stop the job. Any interrupted trial restores the base. A poor prediction can still waste training budget.
- The private journal records the split, exact batch draws, trial margins, losses, norms, elapsed time and work. Verification reconstructs scores, action, update charges and downstream acceptance from those records. It does not independently regenerate the model’s logits or authenticate who recorded the measurements.
- Inference never reruns the pilots. Use approved routes and preserve the original checkpoint. Compare with a cheap classifier before paying for adaptation when the task is just label routing.
